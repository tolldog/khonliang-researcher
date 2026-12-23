"""A paper reached through a landing page with no DOI (USENIX) is matched
against its stored arXiv copy, and the reverse (fr_khonliang-researcher_2853db35
follow-up)."""

import asyncio

import pytest

from khonliang.knowledge.store import KnowledgeEntry, Tier
from researcher import open_access, pipeline, sources
from researcher.fetcher import ContentFormat, FetchResult, _declared_paper_metadata
from researcher.open_access import TitleMatch, lookup_by_title, title_key
from researcher.pipeline import ResearchPipeline

LANDING = "https://www.usenix.org/conference/osdi24/presentation/fu"
ARXIV_ABS = "https://arxiv.org/abs/2401.14351"
TITLE = "ServerlessLLM: Low-Latency Serverless Inference for Large Language Models"


class _Knowledge:
    def __init__(self, entries=()):
        self.entries = list(entries)

    def add(self, entry):
        self.entries.append(entry)

    def get_by_tier(self, tier):
        return [e for e in self.entries if e.tier == tier]


class _Digest:
    def record(self, **kwargs):
        pass


def _pipe(entries=()):
    pipe = ResearchPipeline.__new__(ResearchPipeline)
    pipe._url_index = {}
    pipe.knowledge = _Knowledge(entries)
    pipe.digest = _Digest()
    pipe._build_url_index()
    return pipe


def _stored(entry_id, url, title, **metadata):
    return KnowledgeEntry(
        id=entry_id, tier=Tier.IMPORTED, title=title, content="text", source=url,
        tags=["paper"], metadata={"url": url, **metadata},
    )


def _landing(title=TITLE, **metadata):
    # USENIX wraps acronyms in BibTeX braces in citation_title.
    return FetchResult(
        url=LANDING, title=f"{title} | USENIX", content="abstract " * 4000,
        format=ContentFormat.HTML,
        metadata={"source": "web", "citation_title": "{ServerlessLLM}: {Low-Latency}" + title[26:], **metadata},
    )


def _arxiv(title=TITLE):
    return FetchResult(
        url="https://arxiv.org/html/2401.14351", title=title, content="body " * 4000,
        format=ContentFormat.HTML, metadata={"arxiv_id": "2401.14351", "format_used": "html"},
    )


@pytest.fixture
def net(monkeypatch):
    """Fake fetches and title lookups; records what was called."""
    state = {"pages": {}, "fetched": [], "lookups": [], "matches": []}

    async def fake_fetch_url(url, readability_fallback=None):
        state["fetched"].append(url)
        return state["pages"][url]

    async def fake_fetch_arxiv(arxiv_id):
        state["fetched"].append(f"arxiv:{arxiv_id}")
        return state["pages"][f"arxiv:{arxiv_id}"]

    async def fake_lookup(title, cfg=None):
        state["lookups"].append(title)
        return state["matches"]

    monkeypatch.setattr(pipeline, "fetch_url", fake_fetch_url)
    monkeypatch.setattr(sources, "fetch_url", fake_fetch_url)
    monkeypatch.setattr(sources, "fetch_arxiv", fake_fetch_arxiv)
    monkeypatch.setattr(pipeline, "lookup_by_title", fake_lookup)
    return state


def test_title_key_ignores_braces_case_and_punctuation():
    assert title_key("{ServerlessLLM}: {Low-Latency} Serverless Inference for Large Language Models") \
        == title_key("serverlessllm  low latency serverless inference for large language models")
    assert title_key("Café Société: A Study of Things") == title_key("Cafe Societe — a study of things")
    assert title_key("[2401.14351v2] " + TITLE) == title_key(TITLE)
    assert title_key("Introduction") is None
    assert title_key("A B C D") is None  # under 20 characters
    assert title_key(None) is None


def test_landing_page_matches_stored_arxiv_copy_by_title(net):
    pipe = _pipe([_stored("arx", ARXIV_ABS, TITLE)])
    net["pages"][LANDING] = _landing()

    assert asyncio.run(pipe.ingest_paper(LANDING)) == "arx"
    assert len(pipe.knowledge.entries) == 1
    assert net["lookups"] == []  # local match, no API call
    assert pipe._url_index[LANDING] == "arx"


def test_landing_page_matches_arxiv_copy_with_a_different_title_via_lookup(net):
    # arXiv v1 titles often differ from the camera-ready title.
    pipe = _pipe([_stored("arx", ARXIV_ABS, "Fast Checkpoint Loading for Serverless LLM Inference")])
    net["pages"][LANDING] = _landing()
    net["matches"] = [TitleMatch(source="openalex", arxiv_id="2401.14351")]

    assert asyncio.run(pipe.ingest_paper(LANDING)) == "arx"
    assert len(pipe.knowledge.entries) == 1
    assert len(net["lookups"]) == 1


def test_landing_page_declared_arxiv_id_matches_without_lookup(net):
    pipe = _pipe([_stored("arx", ARXIV_ABS, "Something Else Entirely Here")])
    net["pages"][LANDING] = _landing(page_arxiv_id="2401.14351")

    assert asyncio.run(pipe.ingest_paper(LANDING)) == "arx"
    assert net["lookups"] == []


def test_new_landing_entry_is_indexed_under_its_arxiv_id(net):
    pipe = _pipe()
    net["pages"][LANDING] = _landing()
    net["matches"] = [TitleMatch(source="openalex", arxiv_id="2401.14351", doi="10.48550/arxiv.2401.14351")]

    landing_id = asyncio.run(pipe.ingest_paper(LANDING))
    entry = pipe.knowledge.entries[0]
    assert entry.source == LANDING and entry.metadata["arxiv_id"] == "2401.14351"

    # The arXiv copy later dedups against it without being fetched.
    assert asyncio.run(pipe.ingest_paper(ARXIV_ABS)) == landing_id
    assert "arxiv:2401.14351" not in net["fetched"]
    # And after a restart the index still knows it.
    assert _pipe(pipe.knowledge.entries)._url_index[ARXIV_ABS] == landing_id


def test_arxiv_ingest_after_landing_page_matches_by_title(net):
    pipe = _pipe([_stored("usenix", LANDING, f"{TITLE} | USENIX",
                          citation_title="{ServerlessLLM}: {Low-Latency} Serverless Inference for Large Language Models")])
    net["pages"]["arxiv:2401.14351"] = _arxiv()

    assert asyncio.run(pipe.ingest_paper(ARXIV_ABS)) == "usenix"
    assert len(pipe.knowledge.entries) == 1


def test_web_pages_with_the_same_title_are_not_merged(net):
    # No citation_title: a plain <title> doesn't identify a paper.
    pipe = _pipe()
    for url in ("https://a.example.com/post", "https://b.example.com/post"):
        net["pages"][url] = FetchResult(
            url=url, title="Release Notes for Version Two", content="words " * 400,
            format=ContentFormat.HTML, metadata={"source": "web"},
        )
    ids = [asyncio.run(pipe.ingest_paper(u)) for u in ("https://a.example.com/post", "https://b.example.com/post")]
    assert ids[0] != ids[1] and len(pipe.knowledge.entries) == 2
    assert net["lookups"] == []


def test_papers_with_distinct_arxiv_ids_and_the_same_title_stay_separate(net):
    pipe = _pipe([_stored("other", "https://arxiv.org/abs/2402.06196", "Large Language Models: A Survey")])
    net["pages"]["arxiv:2402.99999"] = _arxiv(title="Large Language Models: A Survey")

    new_id = asyncio.run(pipe.ingest_paper("https://arxiv.org/abs/2402.99999"))
    assert new_id != "other" and len(pipe.knowledge.entries) == 2
    assert pipe._url_index["https://arxiv.org/abs/2402.99999"] == new_id
    # Still separate after a restart.
    restarted = _pipe(pipe.knowledge.entries)
    assert restarted._url_index["https://arxiv.org/abs/2402.99999"] == new_id
    assert restarted._url_index["https://arxiv.org/abs/2402.06196"] == "other"


def test_ambiguous_title_lookup_adopts_no_identifiers(net):
    pipe = _pipe([_stored("arx", "https://arxiv.org/abs/2401.00001", "Unrelated Paper With Another Title")])
    net["pages"][LANDING] = _landing()
    net["matches"] = [
        TitleMatch(source="openalex", arxiv_id="2401.00001"),
        TitleMatch(source="openalex", arxiv_id="2401.14351", doi="10.1145/1"),
    ]
    new_id = asyncio.run(pipe.ingest_paper(LANDING))
    entry = pipe.knowledge.entries[-1]
    assert new_id != "arx" and entry.id == new_id
    assert "arxiv_id" not in entry.metadata and "doi" not in entry.metadata


def test_preprint_and_conference_version_share_one_arxiv_id(net):
    pipe = _pipe([_stored("arx", ARXIV_ABS, "An Earlier Preprint Title For It")])
    net["pages"][LANDING] = _landing()
    net["matches"] = [
        TitleMatch(source="openalex", doi="10.48550/arxiv.2401.14351"),
        TitleMatch(source="openalex", doi="10.5555/osdi24-fu"),
    ]
    assert asyncio.run(pipe.ingest_paper(LANDING)) == "arx"


def test_landing_with_lookup_doi_still_matches_later_arxiv_copy(net):
    # The lookup found only the conference DOI; the arXiv copy arrives later.
    pipe = _pipe()
    net["pages"][LANDING] = _landing()
    net["matches"] = [TitleMatch(source="openalex", doi="10.5555/osdi24-fu")]
    landing_id = asyncio.run(pipe.ingest_paper(LANDING))
    assert pipe.knowledge.entries[0].metadata["ids_via"] == "title_lookup"

    net["pages"]["arxiv:2401.14351"] = _arxiv()
    assert asyncio.run(pipe.ingest_paper(ARXIV_ABS)) == landing_id
    # Same after a restart.
    restarted = _pipe(pipe.knowledge.entries[:1])
    assert restarted._url_index[f"title-noid:{title_key(TITLE)}"] == landing_id


def test_lookup_result_contradicting_the_declared_doi_is_ignored(net):
    pipe = _pipe([_stored("arx", ARXIV_ABS, "An Earlier Preprint Title For It")])
    net["pages"][LANDING] = _landing(page_doi="10.5555/declared")
    net["matches"] = [TitleMatch(source="openalex", doi="10.5555/other", arxiv_id="2401.14351")]
    new_id = asyncio.run(pipe.ingest_paper(LANDING))
    assert new_id != "arx" and pipe.knowledge.entries[-1].metadata.get("arxiv_id") is None


def test_doi_cited_in_page_json_is_not_the_pages_own():
    html = (
        "<html><head><title>Why this paper matters</title>"
        '<script type="application/ld+json">{"citation": {"doi": "10.1234/xyz.5"}}</script>'
        "</head><body>post</body></html>"
    )
    assert "page_doi" not in _declared_paper_metadata(html, "https://blog.example.com/p", "https://blog.example.com/p")
    declared = '<meta name="citation_doi" content="10.1234/xyz.5"><meta name="citation_title" content="A Paper Title Here">'
    meta = _declared_paper_metadata(declared, "https://x.org/p", "https://x.org/p")
    assert meta["page_doi"] == "10.1234/xyz.5" and meta["citation_title"] == "A Paper Title Here"


class _Resp:
    def __init__(self, status, data):
        self.status, self._data = status, data

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(self.status)

    async def json(self, content_type=None):
        return self._data


class _Session:
    def __init__(self, responses, calls):
        self.responses, self.calls = responses, calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(url)
        return _Resp(*self.responses[url])


def _lookup(monkeypatch, responses, cfg=None):
    calls = []
    monkeypatch.setattr(open_access.aiohttp, "ClientSession", lambda *a, **k: _Session(responses, calls))
    return asyncio.run(lookup_by_title(TITLE, cfg)), calls


def test_lookup_by_title_keeps_only_exact_title_matches(monkeypatch):
    results = {"results": [
        {"title": "ServerlessLLM: Something Else About Large Language Models", "ids": {"arxiv": "https://arxiv.org/abs/9999.99999"}},
        {"title": TITLE, "ids": {"doi": "https://doi.org/10.48550/arxiv.2401.14351"},
         "locations": [{"landing_page_url": "http://arxiv.org/abs/2401.14351"}]},
    ]}
    matches, calls = _lookup(monkeypatch, {open_access._OPENALEX_WORKS: (200, results)})
    assert [(m.source, m.arxiv_id, m.doi) for m in matches] == [
        ("openalex", "2401.14351", "10.48550/arxiv.2401.14351")]
    assert calls == [open_access._OPENALEX_WORKS]


def test_lookup_by_title_falls_back_to_semantic_scholar(monkeypatch):
    s2 = {"data": [{"title": TITLE, "externalIds": {"ArXiv": "2401.14351"}}]}
    matches, calls = _lookup(monkeypatch, {
        open_access._OPENALEX_WORKS: (500, None),
        open_access._S2_TITLE_MATCH: (200, s2),
    })
    assert [(m.source, m.arxiv_id) for m in matches] == [("semantic_scholar", "2401.14351")]


def test_lookup_by_title_disabled_or_failing_returns_nothing(monkeypatch):
    matches, calls = _lookup(monkeypatch, {}, cfg={"enabled": False})
    assert matches == [] and calls == []
    matches, _ = _lookup(monkeypatch, {
        open_access._OPENALEX_WORKS: (503, None), open_access._S2_TITLE_MATCH: (429, None),
    })
    assert matches == []
