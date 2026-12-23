"""IEEE Xplore /document/N links: article number -> DOI via the Xplore
Metadata API (with a key), then the DOI's open copy."""

import asyncio
import logging

import pytest

from researcher import open_access, pipeline, sources
from researcher.fetcher import ContentFormat, FetchBlockedError, FetchResult
from researcher.open_access import OpenCopy, ieee_article_number, ieee_doi
from researcher.pipeline import ResearchPipeline

IEEE_URL = "https://ieeexplore.ieee.org/document/10609634"
DOI = "10.1109/ISCA59077.2024.00078"
KEY = "test-key-not-real"


@pytest.mark.parametrize("url, number", [
    ("https://ieeexplore.ieee.org/document/10609634", "10609634"),
    ("https://ieeexplore.ieee.org/document/10609634/", "10609634"),
    ("https://ieeexplore.ieee.org/abstract/document/10609634?casa_token=x", "10609634"),
    ("https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10609634", "10609634"),
    ("https://ieeexplore.ieee.org/xpl/articleDetails.jsp?arnumber=10609634", "10609634"),
    ("https://ieeexplore.ieee.org/document/10609634/references", "10609634"),
    ("https://ieeexplore.ieee.org/xpl/conhome/10609566/proceeding", None),
    ("https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=abc", None),
    ("https://example.com/document/10609634", None),
    ("https://ieeexplore.ieee.org.evil.com/document/1", None),
])
def test_ieee_article_number(url, number):
    assert ieee_article_number(url) == number


class _Resp:
    def __init__(self, status, data):
        self.status, self._data = status, data

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"{self.status} for url with apikey={KEY}")

    async def json(self, content_type=None):
        return self._data


def _api(monkeypatch, status, data):
    calls = []

    class _Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def get(self, url, params=None, headers=None, timeout=None):
            calls.append((url, params))
            return _Resp(status, data)

    monkeypatch.setattr(open_access.aiohttp, "ClientSession", lambda *a, **k: _Session())
    return calls


def test_ieee_doi_needs_a_key(monkeypatch):
    calls = _api(monkeypatch, 200, {})
    assert asyncio.run(ieee_doi("10609634", None)) is None
    assert asyncio.run(ieee_doi("10609634", {"api_key": "  "})) is None
    assert calls == []


def test_ieee_doi_returns_the_matching_articles_doi(monkeypatch):
    calls = _api(monkeypatch, 200, {"total_records": 1, "articles": [
        {"article_number": "10609634", "doi": DOI, "title": "Pre-gated MoE"}]})
    assert asyncio.run(ieee_doi("10609634", {"api_key": KEY})) == DOI.lower()
    assert calls[0][1]["article_number"] == "10609634" and calls[0][1]["apikey"] == KEY


def test_ieee_doi_ignores_other_articles_and_failures(monkeypatch, caplog):
    _api(monkeypatch, 200, {"articles": [{"article_number": "1", "doi": DOI}]})
    assert asyncio.run(ieee_doi("10609634", {"api_key": KEY})) is None
    _api(monkeypatch, 403, None)
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(ieee_doi("10609634", {"api_key": KEY})) is None
    assert KEY not in caplog.text


class _Knowledge:
    def __init__(self):
        self.entries = []

    def add(self, entry):
        self.entries.append(entry)


class _Digest:
    def record(self, **kwargs):
        pass


def _pipe(config):
    pipe = ResearchPipeline.__new__(ResearchPipeline)
    pipe._url_index = {}
    pipe.knowledge = _Knowledge()
    pipe.digest = _Digest()
    pipe.config = config
    return pipe


@pytest.fixture
def calls(monkeypatch):
    seen = {"ieee": [], "open_copy": [], "fetched": []}

    async def fake_ieee_doi(number, cfg=None):
        seen["ieee"].append(number)
        return DOI.lower() if (cfg or {}).get("api_key") else None

    async def fake_resolve(doi, cfg=None):
        seen["open_copy"].append(doi)
        return OpenCopy(doi=doi, source="openalex", arxiv_id="2308.12066")

    async def fake_fetch_arxiv(arxiv_id):
        seen["fetched"].append(f"arxiv:{arxiv_id}")
        return FetchResult(url=f"https://arxiv.org/html/{arxiv_id}", title="Pre-gated MoE",
                           content="body " * 5000, format=ContentFormat.HTML, metadata={})

    async def fake_fetch_url(url, readability_fallback=None):
        seen["fetched"].append(url)
        raise FetchBlockedError(f"{url} returned HTTP 418 (blocked).", url=url)

    monkeypatch.setattr(pipeline, "ieee_doi", fake_ieee_doi)
    monkeypatch.setattr(pipeline, "resolve_open_copy", fake_resolve)
    monkeypatch.setattr(sources, "fetch_arxiv", fake_fetch_arxiv)
    monkeypatch.setattr(pipeline, "fetch_url", fake_fetch_url)
    return seen


def test_ieee_link_with_key_ingests_the_open_copy(calls):
    pipe = _pipe({"fetcher": {"ieee": {"api_key": KEY}}})
    entry_id = asyncio.run(pipe.ingest_paper(IEEE_URL))
    entry = pipe.knowledge.entries[0]
    assert entry.source == "https://arxiv.org/abs/2308.12066"
    assert entry.metadata["doi"] == DOI.lower() and entry.metadata["original_url"] == IEEE_URL
    assert calls["fetched"] == ["arxiv:2308.12066"]  # the IEEE page itself is never fetched
    # Both the IEEE link and the DOI now dedup to it.
    assert asyncio.run(pipe.ingest_paper(IEEE_URL)) == entry_id
    assert asyncio.run(pipe.ingest_paper(f"doi:{DOI}")) == entry_id
    assert len(pipe.knowledge.entries) == 1


def test_ieee_link_whose_doi_is_stored_returns_it_without_fetching(calls):
    pipe = _pipe({"fetcher": {"ieee": {"api_key": KEY}}})
    pipe._url_index[f"https://doi.org/{DOI.lower()}"] = "existing"
    assert asyncio.run(pipe.ingest_paper(IEEE_URL)) == "existing"
    assert calls["fetched"] == [] and calls["open_copy"] == []


def test_ieee_link_without_key_explains_what_to_do(calls):
    pipe = _pipe({})
    with pytest.raises(FetchBlockedError) as err:
        asyncio.run(pipe.ingest_paper(IEEE_URL))
    assert "doi:10.1109/" in str(err.value) and "fetcher.ieee.api_key" in str(err.value)
    assert pipe.knowledge.entries == []


def test_ieee_link_whose_lookup_finds_nothing_says_so(calls, monkeypatch):
    async def no_doi(number, cfg=None):
        return None

    monkeypatch.setattr(pipeline, "ieee_doi", no_doi)
    pipe = _pipe({"fetcher": {"ieee": {"api_key": KEY}}})
    with pytest.raises(FetchBlockedError) as err:
        asyncio.run(pipe.ingest_paper(IEEE_URL))
    assert "found no DOI" in str(err.value) and "fetcher.ieee.api_key" not in str(err.value)
    assert KEY not in str(err.value)
