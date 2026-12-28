"""Passage splitting and pipeline passage lifecycle (fr_khonliang-researcher_349a59d3)."""

import pytest
import yaml

from researcher.passages import MAX_CHARS, heading_title, split_passages
from researcher.pipeline import create_pipeline

_SENTENCES = [
    f"Sentence {i} reports that the {w} method improved recall on benchmark {i % 7}."
    for i, w in enumerate(["retrieval", "anchoring", "chunking", "hashing", "linking"] * 40)
]


def _paper(body_sentences=_SENTENCES):
    half = len(body_sentences) // 2
    return (
        "A Study of Passage Anchors\nJane Doe\n"
        "Abstract\nWe study stable passage addressing for large documents.\n"
        "1 Introduction\n" + " ".join(body_sentences[:half]) + "\n"
        "2 Results\n" + " ".join(body_sentences[half:]) + "\n"
        "References\n[1] Phelps and Wilensky. Robust intra-document locations. 2000.\n"
    )


def test_passages_cover_all_text_and_respect_size_bounds():
    text = _paper()
    passages = split_passages(text)

    covered = bytearray(len(text))
    for p in passages:
        assert text[p.char_start:p.char_end] == p.text
        covered[p.char_start:p.char_end] = b"\1" * (p.char_end - p.char_start)
        assert p.char_end - p.char_start <= MAX_CHARS + 200  # merged tail allowance
    assert all(covered[i] or ch.isspace() for i, ch in enumerate(text))
    sections = [p.path.split("/")[0] for p in passages]
    assert sections[0] == "front"
    assert {"abstract", "1-introduction", "2-results", "references"} <= set(sections)


def test_inserted_sentence_changes_only_nearby_passages():
    before = split_passages(_paper())
    edited = list(_SENTENCES)
    edited.insert(150, "An inserted sentence about a new finding appears here.")
    after = split_passages(_paper(edited))

    # Text, not path: a new cut renumbers later paths in the section, but
    # PassageStore re-attaches unchanged text by hash whatever its path.
    changed = {p.text for p in before} - {p.text for p in after}
    assert len(before) >= 6
    assert len(changed) <= 2


def test_heading_detection():
    assert heading_title("3.2 Results and Discussion") == "3.2 Results and Discussion"
    assert heading_title("A.1 Proof of Lemma 2") == "A.1 Proof of Lemma 2"
    assert heading_title("## Method") == "Method"
    assert heading_title("Introduction") == "Introduction"
    # a wrapped sentence line starting with an article is not a heading
    assert heading_title("A Survey of methods shows that recall improves") is None
    assert heading_title("2 The results in Table 3 show a large gain over every baseline we ran") is None


@pytest.fixture
def pipeline(tmp_path):
    config = {"db_path": str(tmp_path / "researcher.db"), "models": {}, "projects": {}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return create_pipeline(str(path))


@pytest.mark.asyncio
async def test_ingest_reingest_and_strike_manage_passages(pipeline):
    entry_id = await pipeline.ingest_url_with_body("https://example.org/paper", _paper(), title="P")
    first = pipeline.passages.get_passages(entry_id)
    assert first and first[0].path == "front/p1"

    # Re-ingesting the same URL with a corrected body keeps the passage ids.
    fixed = _paper().replace("benchmark 3.", "benchmark three.", 1)
    await pipeline.ingest_url_with_body("https://example.org/paper", fixed, title="P")
    assert [p.passage_id for p in pipeline.passages.get_passages(entry_id)] == [
        p.passage_id for p in first
    ]

    removed = pipeline.strike(entry_id)
    assert removed["passages"] == len(first)
    assert pipeline.passages.get_passages(entry_id, include_orphaned=True) == []


@pytest.mark.asyncio
async def test_backfill_splits_only_papers_without_passages(pipeline):
    entry_id = await pipeline.ingest_url_with_body("https://example.org/a", _paper(), title="A")
    pipeline.passages.remove_passages(entry_id)

    stats = pipeline.backfill_passages()
    assert stats["papers"] == 1 and stats["passages"] > 0
    again = pipeline.backfill_passages()
    assert again["papers"] == 0 and again["skipped"] == 1
    forced = pipeline.backfill_passages(force=True)
    assert forced["papers"] == 1 and forced["minted"] == 0


@pytest.mark.asyncio
async def test_concept_expand_cites_the_matching_passage(pipeline):
    body = _paper() + "\n3 Discussion\nThe Phelps reattachment algorithm needs several descriptors.\n"
    entry_id = await pipeline.ingest_url_with_body("https://example.org/b", body, title="B")
    pipeline.triples.add("Phelps reattachment", "uses", "descriptors", confidence=0.9, source=f"paper:{entry_id}")

    out = await pipeline.concept_expand(["Phelps reattachment"])
    detail = out["Phelps reattachment"]["detail"]
    hit = next(p for p in pipeline.passages.get_passages(entry_id) if "reattachment" in p.text)
    assert f"paper:{entry_id}#{hit.passage_id}" in detail
    assert "§ 3-discussion/p1" in detail
    assert "Sentence 0 reports" not in detail  # not the paper's opening text
