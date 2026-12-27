"""research_idea / link_papers_to_idea linking (bug_khonliang-researcher_c5305966).

research_idea used to skip search hits already in the store and replace
``papers_linked`` with only the newly ingested ids, so stored or hand-fetched
papers never reached brief_idea and a rerun dropped earlier links.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from khonliang.knowledge.store import EntryStatus, KnowledgeEntry, Tier

from researcher.pipeline import DistillResult, ResearchPipeline


class _Knowledge:
    def __init__(self, *entries: KnowledgeEntry):
        self.entries = {e.id: e for e in entries}

    def get(self, entry_id):
        return self.entries.get(entry_id)

    def add(self, entry):
        self.entries[entry.id] = entry

    def set_status(self, entry_id, status):
        self.entries[entry_id].status = status


def _paper(pid: str, status=EntryStatus.INGESTED, **meta) -> KnowledgeEntry:
    return KnowledgeEntry(
        id=pid, tier=Tier.IMPORTED, title=pid, content="text",
        tags=["paper"], status=status, metadata=meta,
    )


def _idea(**meta) -> KnowledgeEntry:
    return KnowledgeEntry(
        id="idea1", tier=Tier.IMPORTED, title="idea", content="idea text",
        tags=["idea"], status=EntryStatus.INGESTED,
        metadata={"claims": ["c"], "search_queries": ["q"], **meta},
    )


def _pipe(knowledge: _Knowledge, url_index: dict) -> ResearchPipeline:
    pipe = ResearchPipeline.__new__(ResearchPipeline)
    pipe.knowledge = knowledge
    pipe.digest = SimpleNamespace(record=lambda **k: None)
    pipe._url_index = dict(url_index)
    return pipe


def _search(monkeypatch, urls):
    import researcher.search_engines as se

    async def fake_search_papers(query, max_results=10, **kwargs):
        return [SimpleNamespace(url=u) for u in urls]

    monkeypatch.setattr(se, "search_papers", fake_search_papers)


@pytest.mark.asyncio
async def test_research_idea_links_stored_hits_and_appends(monkeypatch):
    knowledge = _Knowledge(
        _idea(papers_linked=["manual"]),
        _paper("manual", EntryStatus.DISTILLED),
        _paper("stored", EntryStatus.DISTILLED),
    )
    pipe = _pipe(knowledge, {"https://stored": "stored", "https://manual": "manual"})
    fetched: list[str] = []

    async def ingest_paper(url):
        fetched.append(url)
        knowledge.add(_paper("fresh"))
        pipe._url_index[url] = "fresh"
        return "fresh"

    async def distill(eid):
        knowledge.set_status(eid, EntryStatus.DISTILLED)
        return DistillResult(entry_id=eid, title=eid, success=True)

    pipe.ingest_paper = ingest_paper
    pipe.distill = distill
    _search(monkeypatch, ["https://stored", "https://new"])

    stats = await pipe.research_idea("idea1")

    assert fetched == ["https://new"]  # stored hit linked without a fetch
    assert knowledge.get("idea1").metadata["papers_linked"] == ["manual", "stored", "fresh"]
    assert (stats["papers_new"], stats["papers_existing"], stats["papers_linked"]) == (1, 1, 3)
    assert stats["papers_distilled"] == 1
    assert stats["distill_failures"] == []

    # A rerun keeps every link and does not duplicate the paper tag.
    _search(monkeypatch, ["https://stored"])
    await pipe.research_idea("idea1")
    assert knowledge.get("idea1").metadata["papers_linked"] == ["manual", "stored", "fresh"]
    assert knowledge.get("stored").tags.count("idea:idea1") == 1


@pytest.mark.asyncio
async def test_research_idea_reports_distill_failures(monkeypatch):
    knowledge = _Knowledge(
        _idea(),
        _paper("broken", EntryStatus.FAILED, last_distill_error="summarizer timeout"),
        _paper("pending"),
    )
    pipe = _pipe(knowledge, {"https://broken": "broken", "https://pending": "pending"})
    distilled: list[str] = []

    async def distill(eid):
        distilled.append(eid)
        return DistillResult(entry_id=eid, title=eid, error="no JSON in summary")

    pipe.distill = distill
    _search(monkeypatch, ["https://broken", "https://pending"])

    stats = await pipe.research_idea("idea1")

    assert distilled == ["pending"]  # FAILED entries are left to the queue's retry
    assert stats["papers_distilled"] == 0
    assert stats["distill_failures"] == [
        {"entry_id": "broken", "reason": "summarizer timeout"},
        {"entry_id": "pending", "reason": "no JSON in summary"},
    ]


def test_link_papers_to_idea_by_id_and_url():
    knowledge = _Knowledge(
        _idea(papers_linked=["a"]),
        _paper("a"),
        _paper("b"),
        _paper("c"),
        KnowledgeEntry(id="other_idea", tier=Tier.IMPORTED, title="x", content="x",
                       metadata={"claims": []}),
    )
    pipe = _pipe(knowledge, {"https://arxiv.org/abs/1909.00161": "c"})

    result = pipe.link_papers_to_idea(
        "idea1", ["a", "b", "https://arxiv.org/abs/1909.00161", "nope", "other_idea"],
    )

    assert result == {"linked": ["b", "c"], "already": ["a"], "missing": ["nope", "other_idea"]}
    assert knowledge.get("idea1").metadata["papers_linked"] == ["a", "b", "c"]
    assert "idea:idea1" in knowledge.get("c").tags
    assert pipe.link_papers_to_idea("missing_idea", ["a"]) == {"error": "Idea missing_idea not found"}
