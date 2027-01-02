from types import SimpleNamespace

import pytest
import yaml
from khonliang.knowledge.store import EntryStatus, KnowledgeEntry, Tier

from researcher.batches import _op_reextract_triples
from researcher.grounding import ground_triples, summary_texts, term_grounded, triple_grounded, vocabulary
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


@pytest.mark.parametrize("term, text, grounded", [
    # found by the red-team pass
    ("<benchmark named in the summary>", "A benchmark named in the summary is HumanEval.", False),
    ("retrieval", "dense retrie-\nval over passages", True),
    ("Schünemann", "Heinrich Schunemann, farmer", True),
    ("HumanEval", "evaluated on Human-Eval", True),
    ("Transformer architectures", "a transformer architecture", True),
    ("HashRAG", "we call it Hash-RAG", True),
    ("GPT-5", "compared with GPT-4o", False),
    ("Llama 3.2", "Llama 3.1 baseline", False),
    ("C", "written in Rust", False),
    ("C", "written in C", True),
    # round 2: layered matching must not merge distinct identifiers
    ("X100S", "the X100 camera", False),
    ("SAR", "SARS outbreak", False),
    ("GPT-4o-mini", "compared with GPT-4o", False),
    ("Llama 1.3", "Llama 3.1 baseline", False),
    ("GPT-4", "GPT-3 results in Table 4", False),
    ("Llama 3.1", "the Llama 3.1 baseline", True),
    ("resign", "we re-sign the contract", False),
    ("Go", "an algorithm in Rust", False),
    ("new model", "a new model", False),
    ("機械翻訳", "本研究は画像分類を扱う", False),
    ("画像分類", "本研究は画像分類を扱う", True),
    ("<B, C>", "the pair <B, C> commutes", True),
    ("retrieval", "dense retrie-\n\nval over passages", False),
    # quantities are plain words: a paraphrase may miss one
    ("600 billion token public extract", "a public extract of 600B tokens from the web", True),
    ("30,000 hours LED lifetime", "LED lifetime: 30,000 hours", True),
    ("1852", "married in 1852", True),
    ("1854", "married in 1852", False),
])
def test_adversarial_terms(term, text, grounded):
    assert term_grounded(term, vocabulary(text)) is grounded


def test_summary_keys_and_escapes_are_not_evidence():
    summary = '{"keywords": ["x [P12]"], "authors": ["Sch\\u00fcnemann"], "year": 1852}'
    vocab = vocabulary(*summary_texts(summary))
    assert term_grounded("Schünemann", vocab)
    assert term_grounded("1852", vocab)  # numeric values count
    assert not term_grounded("keywords", vocab)
    assert not term_grounded("P12", vocab)  # citation labels do not


def test_paper_is_a_subject_not_an_object():
    vocab = vocabulary("AFlow is tested on MBPP")
    assert triple_grounded("paper", "MBPP", vocab)
    assert not triple_grounded("AFlow", "paper", vocab)


def test_a_short_term_needs_every_word():
    vocab = vocabulary("graph neural networks")
    assert term_grounded("graph networks", vocab)
    assert not term_grounded("graph transformers", vocab)


@pytest.mark.parametrize("name, placeholder", [
    ("Author 1", True), ("author2", True), ("<author name as written in the paper>", True),
    ("Moses S. Charikar", False), ("Authorship Team", False), ("<b>J. Smith</b>", False),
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

    pipeline.triple_passages.link("p1", "AFlow", "evaluates_on", "HumanEval", ["p1#0"])
    assert pipeline.prune_ungrounded_triples(apply=True)["removed"] == 1
    assert _papers_triples(pipeline) == [("AFlow", "MBPP")]
    # The pruned paper's passage is no longer cited for the surviving fact.
    assert pipeline.triple_passages.remove_entry("p1") == 0
    # Another paper's assertion of the same fact survives (that paper has no text here).
    assert _papers_triples(pipeline, "other") == [("AFlow", "HumanEval")]
