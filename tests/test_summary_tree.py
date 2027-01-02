import asyncio
import re
from types import SimpleNamespace

import pytest
import yaml

from researcher.pipeline import create_pipeline
from researcher.summary_tree import (
    SummaryTreeError,
    build_summary_tree,
    split_citations,
)

_LABEL = re.compile(r"\[(P\d+)\]")


class _Section:
    """Fake section model: gist = the labels it saw; one point per input
    label it saw first, citing that label plus an invented one."""

    def __init__(self, budget=1000, fail_on=None):
        self.budget = budget
        self.fail_on = fail_on
        self.inputs = []

    def input_chars(self):
        return self.budget

    async def handle(self, text):
        self.inputs.append(text)
        if self.fail_on and self.fail_on in text:
            return {"success": False, "error": "model fell over"}
        labels = list(dict.fromkeys(_LABEL.findall(text) + re.findall(r"(P\d+)[,\]]", text)))
        return {
            "success": True,
            "summary": f"covers {labels[0]}..{labels[-1]}",
            "points": [{"text": f"claim from {lab}", "cite": [lab, "P999"]} for lab in labels[:2]],
        }


def _passages(sections=(("1-intro", 3), ("2-method", 4), ("3-results", 3)), size=300):
    out = []
    for name, n in sections:
        for i in range(1, n + 1):
            out.append(SimpleNamespace(
                passage_id=f"id-{name}-{i}", path=f"{name}/p{i}", text=f"{name} text {i} " * (size // 16),
            ))
    return out


@pytest.mark.asyncio
async def test_leaf_runs_stay_in_one_section_and_cite_only_their_passages():
    passages = _passages()
    role = _Section(budget=1000)
    tree = await build_summary_tree(
        passages, role, reduce_chars=100_000, slots=asyncio.Semaphore(2)
    )

    assert tree.levels == 1 and tree.calls == len(tree.leaves)
    by_label = {f"P{i}": p for i, p in enumerate(passages, 1)}
    for leaf_input, leaf in zip(role.inputs, tree.leaves):
        seen = set(_LABEL.findall(leaf_input))
        assert len({by_label[lab].path.split("/")[0] for lab in seen}) == 1  # one section
        assert len(leaf_input) <= role.budget
        for _, cite in leaf.points:
            assert cite and set(cite) <= seen  # invented P999 dropped
    # Every passage is in exactly one leaf run, in reading order.
    covered = [lab for text in role.inputs for lab in _LABEL.findall(text)]
    assert covered == list(by_label)
    # A cited passage's own summary is the points citing it.
    first = passages[0].passage_id
    assert tree.passage_summaries()[first] == "claim from P1"


@pytest.mark.asyncio
async def test_levels_are_added_until_the_top_fits_and_keep_passage_labels():
    passages = _passages(sections=tuple((f"{s}-sec", 4) for s in range(1, 9)))
    role = _Section(budget=1000)
    flat = await build_summary_tree(passages, role, reduce_chars=100_000, slots=asyncio.Semaphore(4))
    budget = len(flat.reduce_input) // 3

    tree = await build_summary_tree(passages, _Section(budget=1000), reduce_chars=budget,
                                    slots=asyncio.Semaphore(4))
    assert tree.levels >= 2
    assert len(tree.reduce_input) <= budget
    # Upper levels still cite leaf passage labels, so citations resolve.
    assert set(re.findall(r"P\d+", tree.reduce_input)) <= set(tree.labels)


@pytest.mark.asyncio
async def test_failed_section_call_fails_the_tree():
    with pytest.raises(SummaryTreeError, match="model fell over"):
        await build_summary_tree(
            _passages(), _Section(fail_on="[P5]"), reduce_chars=100_000, slots=asyncio.Semaphore(1)
        )


@pytest.mark.asyncio
async def test_a_section_reply_that_fails_once_is_retried():
    section = _Section(fail_on="[P5]")
    real = section.handle
    failed = []

    async def flaky(text):
        if "[P5]" in text and not failed:
            failed.append(text)
            return {"success": False, "error": "section summary missing 'summary'"}
        section.fail_on = None
        return await real(text)

    section.handle = flaky
    tree = await build_summary_tree(_passages(), section, reduce_chars=100_000,
                                    slots=asyncio.Semaphore(1))
    assert len(failed) == 1  # the failing reply, then one successful retry of it
    assert [text for text in section.inputs if "[P5]" in text] == failed
    assert tree.leaves


def test_split_citations_strips_labels_into_passage_ids():
    labels = {"P1": "a", "P2": "b", "P3": "c"}
    summary = {
        "abstract": "keeps [P1] untouched",
        "key_findings": ["Gain of 3%, [P1, P3]", "No citation", "Unknown [P9]"],
        "methods": ["Late chunking [P2] and pooling [P2]"],
        "limitations": [],
    }
    cites = split_citations(summary, labels)

    assert summary["key_findings"] == ["Gain of 3%", "No citation", "Unknown"]
    assert summary["methods"] == ["Late chunking and pooling"]
    assert summary["abstract"] == "keeps [P1] untouched"
    assert cites == {"key_findings": [["a", "c"], [], []], "methods": [["b"]]}


_SECTION_BODY = " ".join(f"Sentence {i} measures recall {i}% on benchmark {i}." for i in range(70))


@pytest.fixture
def pipeline(tmp_path):
    config = {"db_path": str(tmp_path / "researcher.db"), "models": {}, "projects": {}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return create_pipeline(str(path))


async def _ok_extract(*a, **k):
    return {"success": True, "triples": []}


@pytest.mark.asyncio
async def test_long_paper_distills_through_the_tree_with_cited_findings(pipeline):
    body = "".join(f"\n{n} {name}\n{_SECTION_BODY}\n" for n, name in
                   enumerate(["Introduction", "Method", "Results", "Discussion"], 1))
    entry_id = await pipeline.ingest_url_with_body("https://example.org/long", body, title="Long")
    passages = pipeline.passages.get_passages(entry_id)
    real = pipeline.summarizer
    assert len(body) > real.input_chars(len(body))  # one call would cut it

    seen = {}

    async def summarize(message, context=None):
        seen["message"], seen["context"] = message, context
        return {"success": True, "summary": {
            "title": "Long", "key_findings": ["Recall rises [P1, P2]", "Stays flat"],
        }}

    pipeline.summarizer = SimpleNamespace(input_chars=real.input_chars, handle=summarize)
    pipeline.section_summarizer = _Section(budget=4000)
    pipeline.extractor = SimpleNamespace(handle=_ok_extract)
    pipeline.assessor = SimpleNamespace(handle=_ok_extract)

    result = await pipeline.distill(entry_id)

    assert result.success
    assert seen["context"] == {"sections": True}
    assert len(seen["message"]) <= real.input_chars(len(body), sections=True)
    summary = pipeline.knowledge.get(f"{entry_id}_summary")
    assert '"Recall rises"' in summary.content  # citations stripped from content
    tree_meta = summary.metadata["summary_tree"]
    assert tree_meta["citations"]["key_findings"] == [
        [passages[0].passage_id, passages[1].passage_id], [],
    ]
    assert tree_meta["sections"][0]["first"] == passages[0].passage_id
    assert pipeline.passages.get_passage(passages[0].passage_id).summary == "claim from P1"

    # Failing re-distill clears the stale passage summaries with the summary.
    pipeline._clear_distillation_artifacts(entry_id)
    assert all(p.summary is None for p in pipeline.passages.get_passages(entry_id))


@pytest.mark.asyncio
async def test_triples_cite_their_passages_and_expand_leads_with_them(pipeline):
    body = "".join(f"\n{n} {name}\n{_SECTION_BODY}\n" for n, name in
                   enumerate(["Introduction", "Method", "Results", "Discussion"], 1))
    entry_id = await pipeline.ingest_url_with_body("https://example.org/t", body, title="T")
    passages = pipeline.passages.get_passages(entry_id)
    real = pipeline.summarizer
    extractor_inputs = []

    async def summarize(message, context=None):
        return {"success": True, "summary": {"title": "T", "key_findings": ["Zorblax beats BM25 by hashing [P3]"]}}

    async def extract(message, **k):
        extractor_inputs.append(message)
        return {"success": True, "triples": [
            {"subject": "Zorblax", "predicate": "Outperforms", "object": "BM25",
             "confidence": 0.9, "cite": ["P3", "P99"]},
            {"subject": "Zorblax", "predicate": "uses_method", "object": "hashing"},
        ]}

    pipeline.summarizer = SimpleNamespace(input_chars=real.input_chars, handle=summarize)
    pipeline.section_summarizer = _Section(budget=4000)
    pipeline.extractor = SimpleNamespace(handle=extract)
    pipeline.assessor = SimpleNamespace(handle=_ok_extract)

    assert (await pipeline.distill(entry_id)).success
    assert "[P3]" in extractor_inputs[0]  # the extractor saw the labels
    # Source token is unchanged; the passage link lives beside it.
    assert {s for t in pipeline.triples.get(subject="Zorblax") for s in t.sources} == {
        f"paper:{entry_id}"
    }
    assert pipeline.triple_passages.passages_for("zorblax", 5) == [
        (entry_id, passages[2].passage_id)
    ]
    detail = (await pipeline.concept_expand(["Zorblax"]))["Zorblax"]["detail"]
    assert detail.startswith("[T § ")
    assert f"paper:{entry_id}#{passages[2].passage_id}" in detail.split("\n\n")[0]

    # A removed triple's link is never returned, and strike drops the rows.
    pipeline.triples.remove_source("Zorblax", "outperforms", "BM25", f"paper:{entry_id}")
    assert pipeline.triple_passages.passages_for("Zorblax", 5) == []
    pipeline.strike(entry_id)
    assert pipeline.triple_passages.remove_entry(entry_id) == 0


@pytest.mark.asyncio
async def test_a_section_that_keeps_failing_falls_back_to_one_call(pipeline):
    body = "".join(f"\n{n} {name}\n{_SECTION_BODY}\n" for n, name in
                   enumerate(["Introduction", "Method", "Results", "Discussion"], 1))
    entry_id = await pipeline.ingest_url_with_body("https://example.org/f", body, title="F")
    real = pipeline.summarizer
    seen = {}

    async def summarize(message, context=None):
        seen["message"], seen["context"] = message, context
        return {"success": True, "summary": {"title": "F", "key_findings": ["One call"]}}

    pipeline.summarizer = SimpleNamespace(input_chars=real.input_chars, handle=summarize)
    pipeline.section_summarizer = _Section(budget=4000, fail_on="[P2]")
    pipeline.extractor = SimpleNamespace(handle=_ok_extract)
    pipeline.assessor = SimpleNamespace(handle=_ok_extract)

    assert (await pipeline.distill(entry_id)).success
    assert seen["context"] is None and seen["message"] == body  # the untreed path
    assert "summary_tree" not in pipeline.knowledge.get(f"{entry_id}_summary").metadata


@pytest.mark.asyncio
async def test_short_paper_keeps_the_single_call(pipeline):
    entry_id = await pipeline.ingest_url_with_body(
        "https://example.org/short", "1 Introduction\nShort paper body.\n", title="Short"
    )
    calls = []

    async def summarize(message, context=None):
        calls.append(context)
        return {"success": True, "summary": {"title": "Short"}}

    pipeline.summarizer = SimpleNamespace(input_chars=pipeline.summarizer.input_chars, handle=summarize)
    pipeline.section_summarizer = _Section()
    pipeline.extractor = SimpleNamespace(handle=_ok_extract)
    pipeline.assessor = SimpleNamespace(handle=_ok_extract)

    assert (await pipeline.distill(entry_id)).success
    assert calls == [None]
    assert pipeline.section_summarizer.inputs == []
    assert "summary_tree" not in pipeline.knowledge.get(f"{entry_id}_summary").metadata
