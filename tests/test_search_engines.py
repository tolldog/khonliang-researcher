"""find_papers relevance: arXiv query construction and result reranking
(bug_khonliang-researcher_afd3e2bc)."""

from __future__ import annotations

import urllib.parse

import pytest
from khonliang.research.engine import BaseEngine, EngineResult

import researcher.search_engines as se
from researcher.search_query import arxiv_search_query, query_terms


# ---------------------------------------------------------------------------
# Query construction
# ---------------------------------------------------------------------------


def test_multi_concept_query_requires_a_quorum_of_terms():
    q = arxiv_search_query("LLM cascade routing cheap model first defer to larger model")
    # Never the old `all:<raw query>` (arXiv ORs the bare terms).
    assert not q.startswith("all:LLM cascade")
    clauses = q.split(" OR ")
    # First 6 distinct content terms ("to" dropped, "model" deduped) choose 3.
    assert len(clauses) == 20
    assert '(all:"LLM" AND all:"cascade" AND all:"routing")' in clauses
    assert 'all:"first"' in q and 'all:"defer"' not in q
    assert all(c.count(" AND ") == 2 for c in clauses)
    assert 'all:"to"' not in q


def test_two_term_query_requires_both():
    assert arxiv_search_query("the calibration of NLI") == 'all:"calibration" AND all:"NLI"'


def test_three_term_query_tolerates_one_missing_term():
    # Strict AND of rare terms can return nothing; any two of three must match.
    assert arxiv_search_query("LLM cascade routing") == (
        '(all:"LLM" AND all:"cascade") OR (all:"LLM" AND all:"routing") '
        'OR (all:"cascade" AND all:"routing")'
    )


def test_query_syntax_in_input_is_neutralized():
    raw = 'negation AND (NLI) ti:"failure"'
    # Operators, field prefixes, parens and quotes never reach arXiv as syntax.
    assert query_terms(raw) == ["negation", "NLI", "ti", "failure"]
    q = arxiv_search_query(raw)
    assert q.startswith('(all:"negation" AND all:"NLI" AND all:"ti") OR ')
    assert 'all:"AND"' not in q and '""' not in q


def test_terms_capped_so_arxiv_accepts_the_query():
    q = arxiv_search_query("alpha beta gamma delta epsilon zeta eta theta iota kappa")
    assert 'all:"zeta"' in q and 'all:"eta"' not in q and "kappa" not in q
    assert len(q.split(" OR ")) == 20


def test_all_stopword_query_still_searches():
    assert query_terms("to be or not to be") == ["to", "be", "or", "not"]
    assert arxiv_search_query("   ") == ""


# ---------------------------------------------------------------------------
# ArxivEngine request + URL canonicalization
# ---------------------------------------------------------------------------

_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2305.05176v1</id>
    <title>FrugalGPT</title>
    <summary>LLM cascade.</summary>
    <author><name>Lingjiao Chen</name></author>
  </entry>
</feed>"""


class _FakeResponse:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    async def text(self):
        return _ATOM


class _FakeSession:
    urls: list[str] = []

    def __init__(self, *a, **k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def get(self, url, **k):
        _FakeSession.urls.append(url)
        return _FakeResponse()


@pytest.mark.asyncio
async def test_arxiv_engine_sends_quorum_query_and_canonical_url(monkeypatch):
    _FakeSession.urls = []
    monkeypatch.setattr(se.aiohttp, "ClientSession", _FakeSession)

    results = await se.ArxivEngine().execute("LLM cascade routing cheap model")

    sent = urllib.parse.parse_qs(urllib.parse.urlparse(_FakeSession.urls[0]).query)
    assert sent["search_query"] == [arxiv_search_query("LLM cascade routing cheap model")]
    assert results[0].url == "https://arxiv.org/abs/2305.05176"
    assert results[0].metadata["arxiv_id"] == "2305.05176"


@pytest.mark.asyncio
async def test_arxiv_engine_skips_request_for_empty_query(monkeypatch):
    _FakeSession.urls = []
    monkeypatch.setattr(se.aiohttp, "ClientSession", _FakeSession)

    assert await se.ArxivEngine().execute("  ") == []
    assert _FakeSession.urls == []


# ---------------------------------------------------------------------------
# search_papers: merge, dedupe, rerank, trim
# ---------------------------------------------------------------------------


class _StaticEngine(BaseEngine):
    def __init__(self, name, results):
        super().__init__()
        self.name = name
        self._results = results
        self.requested: list[int] = []

    async def execute(self, query, **kwargs):
        self.requested.append(kwargs["max_results"])
        return list(self._results)


def _r(title, url, content="", source="arxiv"):
    return EngineResult(title=title, content=content, url=url, source=source)


QUERY = "LLM cascade routing cheap model defer larger model"

OFF_TOPIC = [
    _r("Data Model for Astronomical DataSet Characterisation",
       "https://arxiv.org/abs/1111.11111", "An IVOA data model."),
    _r("Thetis coastal ocean model", "https://arxiv.org/abs/2222.22222",
       "Three-dimensional hydrostatic ocean model."),
]
ON_TOPIC = _r(
    "FrugalGPT: How to Use Large Language Models While Reducing Cost",
    "https://arxiv.org/abs/2305.05176v2",
    "LLM cascade that routes queries to a cheap model first and defers to "
    "larger models when needed.",
)


def _engines(monkeypatch, *engines):
    for engine in engines:
        monkeypatch.setitem(se.ENGINES, engine.name, engine)
    return [e.name for e in engines]


@pytest.mark.asyncio
async def test_on_topic_paper_outranks_engine_order_and_results_are_trimmed(monkeypatch):
    arxiv = _StaticEngine("fake_arxiv", OFF_TOPIC + [ON_TOPIC])
    names = _engines(monkeypatch, arxiv)

    results = await se.search_papers(QUERY, engines=names, max_results=2)

    assert [r.title for r in results][0].startswith("FrugalGPT")
    assert len(results) == 2
    assert results[0].score > results[1].score
    # Over-fetched so reranking has candidates beyond the requested count.
    assert arxiv.requested == [25]


@pytest.mark.asyncio
async def test_arxiv_versions_dedupe_keeping_the_copy_with_an_abstract(monkeypatch):
    # Semantic Scholar ranks it first but has no abstract; the arXiv copy
    # (versioned URL) carries the abstract that matches the query.
    s2_copy = _r(ON_TOPIC.title, "https://arxiv.org/abs/2305.05176",
                 "", source="semantic_scholar")
    names = _engines(
        monkeypatch,
        _StaticEngine("fake_s2", [s2_copy]),
        _StaticEngine("fake_arxiv", [OFF_TOPIC[0], ON_TOPIC]),
    )

    results = await se.search_papers(QUERY, engines=names, max_results=1)

    assert len(results) == 1
    assert results[0].content == ON_TOPIC.content


@pytest.mark.asyncio
async def test_non_arxiv_url_mentioning_arxiv_id_is_not_merged(monkeypatch):
    journal = _r("Journal cascade routing", "https://journal.example/articles/2305.05176?from=arxiv.org",
                 "cascade routing", source="semantic_scholar")
    names = _engines(
        monkeypatch,
        _StaticEngine("fake_s2", [journal]),
        _StaticEngine("fake_arxiv", [ON_TOPIC]),
    )

    results = await se.search_papers(QUERY, engines=names, max_results=5)

    assert {r.url for r in results} == {journal.url, ON_TOPIC.url}


@pytest.mark.asyncio
async def test_untrimmed_search_returns_the_whole_ranked_pool(monkeypatch):
    names = _engines(monkeypatch, _StaticEngine("fake_arxiv", OFF_TOPIC + [ON_TOPIC]))

    results = await se.search_papers(QUERY, engines=names, max_results=1, trim=False)

    assert len(results) == 3
    assert results[0].title.startswith("FrugalGPT")


@pytest.mark.asyncio
async def test_scoring_does_not_mutate_engine_results(monkeypatch):
    cached = _r("cascade routing", "https://example.com/c")
    names = _engines(monkeypatch, _StaticEngine("fake_rss", [cached]))

    first = await se.search_papers("cascade routing", engines=names)
    await se.search_papers("unrelated words entirely", engines=names)

    assert first[0].score == 1.0
    assert cached.score == 0.0


@pytest.mark.asyncio
async def test_max_results_above_pool_cap_is_still_honoured(monkeypatch):
    engine = _StaticEngine("fake", [])
    names = _engines(monkeypatch, engine)

    await se.search_papers("x", engines=names, max_results=80)
    assert await se.search_papers("x", engines=names, max_results=0) == []

    assert engine.requested == [80]


@pytest.mark.asyncio
async def test_embedding_similarity_reorders_when_available(monkeypatch):
    # Equal lexical coverage; the embedder prefers the second paper.
    a = _r("cascade routing A", "https://example.com/a")
    b = _r("cascade routing B", "https://example.com/b")
    names = _engines(monkeypatch, _StaticEngine("fake", [a, b]))

    async def embed(texts):
        assert texts[0].startswith("search_query: ")
        vectors = {"A": [0.0, 1.0], "B": [1.0, 0.0]}
        return [[1.0, 0.0]] + [vectors[t.split()[-1].rstrip(".")] for t in texts[1:]]

    results = await se.search_papers("cascade routing", engines=names, embed=embed)

    assert [r.url for r in results] == ["https://example.com/b", "https://example.com/a"]


@pytest.mark.asyncio
async def test_embedder_failure_falls_back_to_lexical_ranking(monkeypatch):
    names = _engines(monkeypatch, _StaticEngine("fake_arxiv", OFF_TOPIC + [ON_TOPIC]))

    async def unavailable(texts):
        return []  # RelevanceScorer.embed on Ollama errors

    results = await se.search_papers(QUERY, engines=names, max_results=3, embed=unavailable)

    assert results[0].title.startswith("FrugalGPT")
    assert 0.0 <= results[-1].score <= 1.0
