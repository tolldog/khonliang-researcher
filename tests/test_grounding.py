from types import SimpleNamespace

import pytest
import yaml
from khonliang.knowledge.store import EntryStatus, KnowledgeEntry, Tier

from researcher.batches import _op_reextract_triples
from researcher.grounding import ground_triples, term_grounded, vocabulary
from researcher.pipeline import create_pipeline
from researcher.roles import _PLACEHOLDER_AUTHOR

_TEXT = ("We present AFlow, a workflow search method, and compare it with traditional "
         "annotation-free baselines on the MBPP benchmark.")


def test_copied_example_entities_are_dropped_and_paraphrases_kept():
    vocab = vocabulary(_TEXT)
    kept, dropped = ground_triples([
        {"subject": "AFlow", "predicate": "evaluates_on", "object": "HumanEval"},
        {"subject": "MAGRPO", "predicate": "improves_on", "object": "GRPO"},
        {"subject": "AFlow", "predicate": "evaluates_on", "object": "MBPP"},
        {"subject": "paper", "predicate": "evaluates_on", "object": "MBPP benchmark"},
        # three significant words, one missing: a paraphrase, kept
        {"subject": "AFlow", "predicate": "outperforms", "object": "traditional workflow baselines search"},
    ], vocab)
    assert [t["object"] for t in dropped] == ["HumanEval", "GRPO"]
    assert len(kept) == 3


def test_a_short_term_needs_every_word():
    vocab = vocabulary("graph neural networks")
    assert term_grounded("graph networks", vocab)
    assert not term_grounded("graph transformers", vocab)


@pytest.mark.parametrize("name, placeholder", [
    ("Author 1", True), ("author2", True), ("<author name as written in the paper>", True),
    ("Moses S. Charikar", False), ("Authorship Team", False),
])
def test_placeholder_authors(name, placeholder):
    assert bool(_PLACEHOLDER_AUTHOR.match(name)) is placeholder


@pytest.fixture
def pipeline(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"db_path": str(tmp_path / "researcher.db"), "models": {}, "projects": {}}))
    p = create_pipeline(str(path))
    p.knowledge.add(KnowledgeEntry("p1", Tier.IMPORTED, "P1", _TEXT, "research", "https://example.test/p1",
                                   tags=["paper"], status=EntryStatus.DISTILLED,
                                   metadata={"url": "https://example.test/p1"}))
    p.knowledge.add(KnowledgeEntry("p1_summary", Tier.DERIVED, "Summary: P1", '{"title": "P1"}',
                                   "research", tags=["summary"], metadata={"parent_id": "p1"}))
    return p


def _papers_triples(pipeline, entry_id="p1"):
    return sorted((t.subject, t.object) for t in pipeline.triples.get(limit=None)
                  if f"paper:{entry_id}" in t.sources)


@pytest.mark.asyncio
async def test_reextract_keeps_old_triples_when_nothing_new_is_grounded(pipeline):
    pipeline.store_paper_triples("p1", [{"subject": "AFlow", "predicate": "evaluates_on", "object": "MBPP"}],
                                 source_texts=(_TEXT,))

    async def leaked(*a, **k):
        return {"success": True, "triples": [{"subject": "MAGRPO", "predicate": "improves_on", "object": "GRPO"}]}
    pipeline.extractor = SimpleNamespace(handle=leaked)

    outcome = await _op_reextract_triples(pipeline, "p1")
    assert outcome.status == "failed"
    assert _papers_triples(pipeline) == [("AFlow", "MBPP")]


def test_prune_reports_then_removes_only_ungrounded_triples(pipeline):
    pipeline.triples.add("AFlow", "evaluates_on", "MBPP", source="paper:p1")
    pipeline.triples.add("AFlow", "evaluates_on", "HumanEval", source="paper:p1")
    pipeline.triples.add("AFlow", "evaluates_on", "HumanEval", source="paper:other")

    report = pipeline.prune_ungrounded_triples()
    assert (report["ungrounded"], report["removed"]) == (1, 0)
    assert len(_papers_triples(pipeline)) == 2

    assert pipeline.prune_ungrounded_triples(apply=True)["removed"] == 1
    assert _papers_triples(pipeline) == [("AFlow", "MBPP")]
    # Another paper's assertion of the same fact survives (that paper has no text here).
    assert _papers_triples(pipeline, "other") == [("AFlow", "HumanEval")]
