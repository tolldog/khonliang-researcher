"""Split stored papers into addressable passages (fr_khonliang-researcher_349a59d3).

Passages are written to ollama-khonliang's ``PassageStore``, which keeps
each ``passage_id`` stable across re-ingest. This module only decides where
the boundaries go, and it does that so boundaries stay put when the text
changes nearby:

1. **Sections first.** Lines that look like headings (markdown ``#``,
   numbered ``3.2 Results``, or a bare known name like ``Introduction``)
   start a section. The section's key is a slug of the heading, so a
   passage's ``path`` (``3.2-results/p4``) doesn't shift when an earlier
   section grows.
2. **Content-defined cuts inside a section.** Stored papers are mostly
   line-wrapped extraction text without blank lines, so the splitter works
   on sentences. A passage ends at a blank line or after a sentence whose
   own hash hits 1 in ``_CUT_MODULUS``, once it holds ``MIN_CHARS``, or at
   ``MAX_CHARS`` regardless. Because the cut depends on the sentence's own
   text, an inserted sentence moves at most the boundary next to it, not
   every boundary after it (fixed-size packing would shift all of them).
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterator, List, Tuple

from khonliang.knowledge.passages import PassageInput, normalize_text

MIN_CHARS = 800
MAX_CHARS = 3000
# A section's last passage shorter than this joins the passage before it.
MIN_TAIL_CHARS = 200
_CUT_MODULUS = 6

_KNOWN_SECTIONS = {
    "abstract", "introduction", "related work", "background", "preliminaries",
    "method", "methods", "methodology", "experiments",
    "experimental setup", "evaluation", "results", "discussion", "analysis",
    "limitations", "conclusion", "conclusions", "future work", "references",
    "bibliography", "acknowledgements", "acknowledgments", "appendix",
}
_MD_HEADING = re.compile(r"^#{1,6}\s+(\S.*)$")
# "3 Results", "3.2 Results", "A.1 Proofs"; at most 8 words of title.
_NUMBERED_HEADING = re.compile(
    r"^(\d{1,2}(?:\.\d{1,2}){0,3}|[A-Z](?:\.\d{1,2}){1,3})\.?\s+([A-Z][^.!?]{1,80})$"
)
_MAX_HEADING_WORDS = 8
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_BLANK_LINE = re.compile(r"\n[ \t]*\n")
_SLUG = re.compile(r"[^a-z0-9.]+")


@dataclass
class _Section:
    key: str
    start: int
    end: int


def heading_title(line: str) -> str | None:
    """The heading text if ``line`` (stripped) looks like a section heading."""
    line = line.strip()
    if not line or len(line) > 100:
        return None
    m = _MD_HEADING.match(line)
    if m:
        return m.group(1).strip()
    m = _NUMBERED_HEADING.match(line)
    if m and len(m.group(2).split()) <= _MAX_HEADING_WORDS:
        return f"{m.group(1)} {m.group(2).strip()}"
    if line.rstrip(":").lower() in _KNOWN_SECTIONS:
        return line.rstrip(":")
    return None


def _slug(title: str) -> str:
    return _SLUG.sub("-", title.lower()).strip("-") or "section"


def _sections(text: str) -> List[_Section]:
    heads: List[Tuple[int, str | None]] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        title = heading_title(line)
        if title is not None:
            heads.append((pos, title))
        pos += len(line)
    if not heads or heads[0][0] > 0:
        heads.insert(0, (0, None))  # text before the first heading
    sections: List[_Section] = []
    seen: dict[str, int] = {}
    for i, (start, title) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(text)
        key = "front" if title is None else _slug(title)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            key = f"{key}~{seen[key]}"
        sections.append(_Section(key, start, end))
    return sections


def _units(text: str, start: int, end: int) -> Iterator[Tuple[int, int, bool]]:
    """(start, end, ends_paragraph) for each sentence in ``text[start:end]``."""
    for pstart, pend in _spans(_BLANK_LINE, text, start, end):
        for sstart, send in _spans(_SENTENCE_END, text, pstart, pend):
            yield sstart, send, send == pend


def _spans(sep: re.Pattern, text: str, start: int, end: int) -> Iterator[Tuple[int, int]]:
    cursor = start
    for m in sep.finditer(text, start, end):
        if m.start() > cursor:
            yield cursor, m.start()
        cursor = m.end()
    if end > cursor:
        yield cursor, end


def _cuts_here(sentence: str) -> bool:
    digest = hashlib.blake2b(normalize_text(sentence).encode(), digest_size=4).digest()
    return int.from_bytes(digest, "big") % _CUT_MODULUS == 0


def _hard_split(text: str, start: int, end: int) -> Iterator[Tuple[int, int]]:
    """Split an over-long run (a table, a run-on line) at whitespace near MAX_CHARS."""
    while end - start > MAX_CHARS:
        cut = text.rfind(" ", start + MIN_CHARS, start + MAX_CHARS)
        cut = cut if cut > start else start + MAX_CHARS
        yield start, cut
        start = cut
    yield start, end


def split_passages(text: str) -> List[PassageInput]:
    """Passages of ``text`` in reading order, offsets into ``text`` itself."""
    out: List[PassageInput] = []
    for section in _sections(text):
        n = 0
        cur_start: int | None = None
        cur_end = section.start

        def flush(upto: int, *, section_end: bool = False) -> None:
            nonlocal n, cur_start
            if cur_start is None:
                return
            if section_end and n and upto - cur_start < MIN_TAIL_CHARS:
                last = out[-1]
                out[-1] = PassageInput(last.path, text[last.char_start:upto], last.char_start, upto)
                cur_start = None
                return
            for s, e in _hard_split(text, cur_start, upto):
                chunk = text[s:e]
                if chunk.strip():
                    n += 1
                    out.append(PassageInput(f"{section.key}/p{n}", chunk, s, e))
            cur_start = None

        for s, e, ends_paragraph in _units(text, section.start, section.end):
            # Cut at the sentence boundary rather than mid-sentence when this
            # sentence would push the passage past MAX_CHARS.
            if cur_start is not None and e - cur_start > MAX_CHARS:
                flush(cur_end)
            if cur_start is None:
                cur_start = s
            cur_end = e
            size = cur_end - cur_start
            if size >= MAX_CHARS or (
                size >= MIN_CHARS and (ends_paragraph or _cuts_here(text[s:e]))
            ):
                flush(cur_end)
        flush(cur_end, section_end=True)
    return out
