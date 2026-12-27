"""research_idea / link_papers_to_idea linking (bug_khonliang-researcher_c5305966).

research_idea used to skip search hits already in the store and replace
``papers_linked`` with only the newly ingested ids, so stored or hand-fetched
papers never reached brief_idea and a rerun dropped earlier links.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
from khonliang.knowledge.store import EntryStatus, KnowledgeEntry, Tier

from researcher.pipeline import DistillResult, ResearchPipeline


class _Knowledge:
    """In-memory store handing out detached copies, like the SQLite store."""

    def __init__(self, *entries: KnowledgeEntry):
        self.entries = {e.id: e for e in entries}

    def get(self, entry_id):
        return copy.deepcopy(self.entries.get(entry_id))

    def add(self, entry):
        self.entries[entry.id] = copy.deepcopy(entry)

    def set_status(self, entry_id, status):
        self.entries[entry_id].status = status


def _paper(pid: str, status=EntryStatus.INGESTED, **meta) -> KnowledgeEntry:
    return KnowledgeEntry(
        id=pid, tier=Tier.IMPORTED, title=pid, content="text",
        tags=["paper"], status=status, metadata={"url": f"https://x/{pid}", **meta},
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
    pipe.relevance = SimpleNamespace(embed=None)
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
async def test_research_idea_links_stored_arxiv_alias_past_fetch_budget(monkeypatch):
    """An arXiv PDF hit resolves to the stored abs entry without a fetch, so
    the fetch budget does not keep it out."""
    knowledge = _Knowledge(_idea(), _paper("yin", EntryStatus.DISTILLED))
    pipe = _pipe(knowledge, {"https://arxiv.org/abs/1909.00161": "yin"})

    async def ingest_paper(url):
        raise AssertionError(f"fetched {url}")

    pipe.ingest_paper = ingest_paper
    _search(monkeypatch, ["https://arxiv.org/pdf/1909.00161"])

    stats = await pipe.research_idea("idea1", max_papers=0)

    assert knowledge.get("idea1").metadata["papers_linked"] == ["yin"]
    assert stats["papers_existing"] == 1


@pytest.mark.asyncio
async def test_research_idea_counts_malformed_hit_as_fetch_failure(monkeypatch):
    knowledge = _Knowledge(_idea(), _paper("ok", EntryStatus.DISTILLED))
    pipe = _pipe(knowledge, {"https://ok": "ok"})

    async def ingest_paper(url):
        raise ValueError("Invalid IPv6 URL")

    pipe.ingest_paper = ingest_paper
    _search(monkeypatch, ["https://[broken", "https://ok"])

    stats = await pipe.research_idea("idea1")

    assert stats["fetch_failures"] == 1
    assert knowledge.get("idea1").metadata["papers_linked"] == ["ok"]


@pytest.mark.asyncio
async def test_research_idea_keeps_links_added_while_fetching(monkeypatch):
    knowledge = _Knowledge(_idea(), _paper("manual"), _paper("fresh"))
    pipe = _pipe(knowledge, {})

    async def ingest_paper(url):
        # A link_paper_to_idea call lands while research_idea awaits the fetch.
        pipe.link_papers_to_idea("idea1", ["manual"])
        return "fresh"

    pipe.ingest_paper = ingest_paper
    _search(monkeypatch, ["https://new"])

    await pipe.research_idea("idea1", auto_distill=False)

    assert knowledge.get("idea1").metadata["papers_linked"] == ["manual", "fresh"]


@pytest.mark.asyncio
async def test_research_idea_reports_distill_failures(monkeypatch):
    knowledge = _Knowledge(
        _idea(),
        _paper("broken", EntryStatus.FAILED, last_distill_error="summarizer timeout"),
        _paper("pending"),
        _paper("locked"),
        _paper("busy", EntryStatus.PROCESSING),
    )
    pipe = _pipe(knowledge, {
        "https://broken": "broken", "https://pending": "pending",
        "https://locked": "locked", "https://busy": "busy",
    })
    distilled: list[str] = []

    async def distill(eid):
        distilled.append(eid)
        if eid == "locked":
            return DistillResult(entry_id=eid, title=eid, skipped=True)
        return DistillResult(entry_id=eid, title=eid, error="no JSON in summary")

    pipe.distill = distill
    _search(monkeypatch, ["https://broken", "https://pending", "https://locked", "https://busy"])

    stats = await pipe.research_idea("idea1")

    assert distilled == ["pending", "locked"]  # FAILED entries are left to the queue's retry
    assert stats["papers_distilled"] == 0
    assert stats["papers_distilling"] == 2  # lock skip + PROCESSING: pending, not failed
    assert stats["distill_failures"] == [
        {"entry_id": "broken", "reason": "summarizer timeout"},
        {"entry_id": "pending", "reason": "no JSON in summary"},
    ]


@pytest.mark.asyncio
async def test_reingesting_idea_keeps_paper_links():
    knowledge = _Knowledge()
    pipe = _pipe(knowledge, {})

    async def parse(_text):
        return {"success": True, "title": "Intent", "claims": ["c"], "search_queries": ["q"]}

    async def no_triples(*_a):
        return 0

    pipe.idea_parser = SimpleNamespace(handle=parse)
    pipe._extract_idea_triples = no_triples
    pipe._catalog_upsert_idea = lambda _entry: None

    idea_id = await pipe.ingest_idea("intent classification text")
    idea = knowledge.get(idea_id)
    idea.metadata["papers_linked"] = ["yin"]
    knowledge.add(idea)
    assert await pipe.ingest_idea("intent classification text") == idea_id

    assert knowledge.get(idea_id).metadata["papers_linked"] == ["yin"]


def test_link_papers_to_idea_by_id_and_url():
    knowledge = _Knowledge(
        _idea(papers_linked=["a"]),
        _paper("a"),
        _paper("b"),
        _paper("c"),
        _paper("local", url="file:///home/u/paper.pdf"),
        KnowledgeEntry(id="other_idea", tier=Tier.IMPORTED, title="x", content="x",
                       tags=["idea"], metadata={"claims": []}),
        KnowledgeEntry(id="repo", tier=Tier.IMPORTED, title="r", content="r",
                       tags=["repo"], metadata={}),
    )
    pipe = _pipe(knowledge, {"https://arxiv.org/abs/1909.00161": "c"})

    result = pipe.link_papers_to_idea(
        "idea1",
        ["a", "b", "https://arxiv.org/pdf/1909.00161", "local", "nope", "https://[broken",
         "other_idea", "repo"],
    )

    assert result == {
        "linked": ["b", "c", "local"],
        "already": ["a"],
        "missing": ["nope", "https://[broken", "other_idea", "repo"],
    }
    assert knowledge.get("idea1").metadata["papers_linked"] == ["a", "b", "c", "local"]
    assert "idea:idea1" in knowledge.get("c").tags
    assert pipe.link_papers_to_idea("missing_idea", ["a"]) == {"error": "Idea missing_idea not found"}


def _ranked_search(monkeypatch, pools=None):
    """search_papers stand-in: max_results is a total, not per engine, and
    trim=False returns the query's whole ranked pool (10 hits by default)."""
    import researcher.search_engines as se

    async def fake_search_papers(query, max_results=10, trim=True, **kwargs):
        hits = [f"https://{query}{i}" for i in range((pools or {}).get(query, 10))]
        return [SimpleNamespace(url=u) for u in (hits[:max_results] if trim else hits)]

    monkeypatch.setattr(se, "search_papers", fake_search_papers)


def _fetcher(knowledge, failing):
    fetched: list[str] = []

    async def ingest_paper(url):
        fetched.append(url)
        if url in failing:
            return None  # paywalled / unreachable
        eid = url.removeprefix("https://")
        knowledge.add(_paper(eid))
        return eid

    return ingest_paper, fetched


@pytest.mark.asyncio
async def test_research_idea_walks_past_failed_fetches(monkeypatch):
    """search_papers returns max_results in total, not per engine: when every
    hit in the query's share fails to fetch, research_idea keeps walking the
    ranked candidates instead of ending the idea with zero papers."""
    knowledge = _Knowledge(_idea())
    pipe = _pipe(knowledge, {})
    _ranked_search(monkeypatch)
    failing = {f"https://q{i}" for i in range(8)}
    pipe.ingest_paper, fetched = _fetcher(knowledge, failing)

    stats = await pipe.research_idea("idea1", max_papers=1, auto_distill=False)

    assert fetched == [f"https://q{i}" for i in range(9)]
    assert knowledge.get("idea1").metadata["papers_linked"] == ["q8"]
    assert (stats["papers_new"], stats["fetch_failures"]) == (1, 8)


@pytest.mark.asyncio
async def test_research_idea_stored_hits_do_not_spend_the_fetch_budget(monkeypatch):
    """A rerun whose top hit is already linked still fetches the next paper."""
    knowledge = _Knowledge(_idea(papers_linked=["q0"]), _paper("q0", EntryStatus.DISTILLED))
    pipe = _pipe(knowledge, {"https://q0": "q0"})
    _ranked_search(monkeypatch)
    pipe.ingest_paper, fetched = _fetcher(knowledge, set())

    stats = await pipe.research_idea("idea1", max_papers=1, auto_distill=False)

    assert fetched == ["https://q1"]  # stops at the next fetch once the budget is spent
    assert knowledge.get("idea1").metadata["papers_linked"] == ["q0", "q1"]
    assert (stats["papers_new"], stats["papers_existing"]) == (1, 1)


@pytest.mark.asyncio
async def test_research_idea_gives_a_dry_query_s_slots_to_the_others(monkeypatch):
    knowledge = _Knowledge(_idea(search_queries=["qa", "qb"]))
    pipe = _pipe(knowledge, {})
    _ranked_search(monkeypatch, {"qa": 0, "qb": 4})
    pipe.ingest_paper, fetched = _fetcher(knowledge, set())

    stats = await pipe.research_idea("idea1", max_papers=3, auto_distill=False)

    assert knowledge.get("idea1").metadata["papers_linked"] == ["qb0", "qb1", "qb2"]
    assert stats["papers_new"] == 3


@pytest.mark.asyncio
async def test_research_idea_gives_each_query_its_share_before_spares(monkeypatch):
    knowledge = _Knowledge(_idea(search_queries=["qa", "qb"]))
    pipe = _pipe(knowledge, {})
    _ranked_search(monkeypatch)
    pipe.ingest_paper, fetched = _fetcher(knowledge, {"https://qa0"})

    stats = await pipe.research_idea("idea1", max_papers=2, auto_distill=False)

    assert fetched == ["https://qa0", "https://qa1", "https://qb0"]
    assert knowledge.get("idea1").metadata["papers_linked"] == ["qa1", "qb0"]
    assert (stats["papers_new"], stats["fetch_failures"]) == (2, 1)


@pytest.mark.asyncio
async def test_research_idea_links_stored_hit_ranked_below_unfetched_one(monkeypatch):
    """With the fetch budget spent, a hit needing a fetch is skipped, not the
    end of the query: the stored hit ranked under it is still linked. Stored
    hits far down the pool are not."""
    knowledge = _Knowledge(_idea(), _paper("q1", EntryStatus.DISTILLED), _paper("q7", EntryStatus.DISTILLED))
    pipe = _pipe(knowledge, {"https://q1": "q1", "https://q7": "q7"})
    _ranked_search(monkeypatch)
    pipe.ingest_paper, fetched = _fetcher(knowledge, set())

    stats = await pipe.research_idea("idea1", max_papers=0)

    assert fetched == []
    assert knowledge.get("idea1").metadata["papers_linked"] == ["q1"]
    assert (stats["papers_existing"], stats["papers_found"]) == (1, 2)
