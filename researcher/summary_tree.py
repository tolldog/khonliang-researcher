"""Summary tree for papers longer than one summarizer call can read.

RAPTOR-style map-reduce over a paper's stored passages:

1. Label passages ``P1..Pn`` in reading order and pack consecutive passages
   of one section into runs that fit the section model's window.
2. Map: ``SectionSummarizerRole`` turns each run into a gist plus points
   that cite the labels of the passages stating them.
3. While the rendered section summaries exceed the paper summarizer's
   input budget, summarize consecutive runs of them again (a new level);
   labels pass through unchanged, so every point still cites passages.
4. The paper summarizer reads the top level and cites labels in its
   findings/methods/results/limitations; ``split_citations`` strips them
   back out into passage ids.

Labels are short and positional so the model never has to copy a 20-char
passage id; they map back through ``SummaryTree.labels``.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from researcher.roles import _clean_for_json

# Levels above the leaves before giving up: each level packs several
# summaries per call, so 3 covers far more than the largest stored paper.
MAX_LEVELS = 3
CITED_KEYS = ("key_findings", "methods", "results", "limitations")

# A citation plus a "," or ";" the model left before it ("rose 3%, [P2]").
_CITE = re.compile(r"[,;]?\s*\[\s*(P\d+(?:\s*,\s*P\d+)*)\s*\]")


class SummaryTreeError(RuntimeError):
    """The tree could not be built (a section call failed, or no fit)."""


@dataclass
class TreeNode:
    path: str
    summary: str
    points: List[Tuple[str, List[str]]] = field(default_factory=list)

    def render(self) -> str:
        lines = [f"## {self.path}: {self.summary}"]
        for text, cite in self.points:
            lines.append(f"- {text} [{', '.join(cite)}]" if cite else f"- {text}")
        return "\n".join(lines)


@dataclass
class SummaryTree:
    reduce_input: str
    labels: Dict[str, str]  # "P3" -> passage_id
    leaves: List[TreeNode]
    leaf_spans: List[Tuple[str, str]]  # (first, last) passage_id per leaf
    levels: int
    calls: int

    def passage_summaries(self) -> Dict[str, str]:
        """Each cited passage's own summary: the leaf points that cite it."""
        out: Dict[str, List[str]] = {}
        for node in self.leaves:
            for text, cite in node.points:
                for label in cite:
                    out.setdefault(self.labels[label], []).append(text)
        return {pid: "\n".join(texts) for pid, texts in out.items()}

    def metadata(self, citations: Dict[str, List[List[str]]]) -> Dict[str, Any]:
        return {
            "levels": self.levels,
            "calls": self.calls,
            "sections": [
                {"path": n.path, "first": first, "last": last, "summary": n.summary}
                for n, (first, last) in zip(self.leaves, self.leaf_spans)
            ],
            "citations": citations,
        }


def _section_of(path: str) -> str:
    return path.rsplit("/", 1)[0]


def _pack(items: Sequence[Tuple[str, str]], budget: int) -> List[List[int]]:
    """Consecutive runs of ``(key, text)`` items, each at most ``budget``
    chars joined, never mixing keys. An item over budget runs alone."""
    runs: List[List[int]] = []
    size = 0
    key: Optional[str] = None
    for i, (k, text) in enumerate(items):
        cost = len(text) + 2
        if runs and k == key and size + cost <= budget:
            runs[-1].append(i)
            size += cost
        else:
            runs.append([i])
            size = cost
            key = k
    return runs


def _points(raw: Any, known: set) -> List[Tuple[str, List[str]]]:
    out: List[Tuple[str, List[str]]] = []
    for p in raw if isinstance(raw, list) else []:
        if isinstance(p, dict):
            text = str(p.get("text") or "").strip()
            cite = p.get("cite") if isinstance(p.get("cite"), list) else []
            labels = [str(c).strip() for c in cite]
        elif isinstance(p, str):
            text = _CITE.sub("", p).strip()
            labels = [lab.strip() for m in _CITE.finditer(p) for lab in m.group(1).split(",")]
        else:
            continue
        if text:
            out.append((text, list(dict.fromkeys(lab for lab in labels if lab in known))))
    return out


async def build_summary_tree(
    passages: Sequence[Any],
    section_role: Any,
    *,
    reduce_chars: int,
    slots: asyncio.Semaphore,
) -> SummaryTree:
    """Summarize ``passages`` (one paper, reading order) into a tree whose
    top level fits ``reduce_chars``. Raises ``SummaryTreeError``."""
    budget = section_role.input_chars()
    if budget <= 0 or reduce_chars <= 0:
        raise SummaryTreeError("context window leaves no room; raise model_num_ctx")
    labels = {f"P{i}": p.passage_id for i, p in enumerate(passages, 1)}
    known = set(labels)
    calls = 0

    async def summarize(path: str, text: str, allowed: set) -> TreeNode:
        nonlocal calls
        for _ in range(2):  # a malformed model reply is usually not repeated
            async with slots:
                resp = await section_role.handle(text[:budget])
            calls += 1
            if resp.get("success"):
                break
        if not resp.get("success"):
            raise SummaryTreeError(f"section {path}: {resp.get('error') or 'failed'}")
        return TreeNode(path, resp["summary"], _points(resp.get("points"), allowed))

    items = [
        (_section_of(p.path), f"[P{i}] {_clean_for_json(p.text)}")
        for i, p in enumerate(passages, 1)
    ]
    runs = _pack(items, budget)
    leaves = list(await asyncio.gather(*(
        summarize(
            items[run[0]][0],
            "\n\n".join(items[i][1] for i in run),
            {f"P{i + 1}" for i in run},
        )
        for run in runs
    )))
    spans = [(passages[run[0]].passage_id, passages[run[-1]].passage_id) for run in runs]

    nodes, levels = leaves, 1
    while sum(len(n.render()) + 2 for n in nodes) > reduce_chars:
        if levels > MAX_LEVELS:
            raise SummaryTreeError(f"still over budget after {MAX_LEVELS} levels")
        rendered = [("", n.render()) for n in nodes]
        groups = _pack(rendered, budget)
        if len(groups) == len(nodes):
            raise SummaryTreeError("section summaries too long to combine")
        nodes = list(await asyncio.gather(*(
            summarize(
                nodes[g[0]].path if len(g) == 1 else f"{nodes[g[0]].path} .. {nodes[g[-1]].path}",
                "\n\n".join(rendered[i][1] for i in g),
                known,
            )
            for g in groups
        )))
        levels += 1

    return SummaryTree(
        reduce_input="\n\n".join(n.render() for n in nodes),
        labels=labels,
        leaves=leaves,
        leaf_spans=spans,
        levels=levels,
        calls=calls,
    )


def split_citations(summary: Dict[str, Any], labels: Dict[str, str]) -> Dict[str, List[List[str]]]:
    """Strip ``[P#]`` citations from the cited summary fields in place.

    Returns ``{field: [[passage_id, ...] per item]}`` for fields where any
    item cited a known label; consumers keep reading plain strings.
    """
    out: Dict[str, List[List[str]]] = {}
    for key in CITED_KEYS:
        items = summary.get(key)
        if not isinstance(items, list):
            continue
        cleaned: List[Any] = []
        cites: List[List[str]] = []
        for item in items:
            if not isinstance(item, str):
                cleaned.append(item)
                cites.append([])
                continue
            found = [lab.strip() for m in _CITE.finditer(item) for lab in m.group(1).split(",")]
            cites.append(list(dict.fromkeys(labels[lab] for lab in found if lab in labels)))
            cleaned.append(_CITE.sub("", item).strip())
        summary[key] = cleaned
        if any(cites):
            out[key] = cites
    return out
