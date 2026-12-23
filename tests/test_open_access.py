"""DOI open-copy resolution (fr_khonliang-researcher_2853db35)."""

import asyncio

import pytest

from researcher import open_access, pipeline, sources
from researcher.fetcher import ContentFormat, FetchNoContentError, FetchResult
from researcher.open_access import (
    OpenCopy,
    extract_doi,
    extract_page_identifiers,
    resolve_open_copy,
)
from researcher.pipeline import ResearchPipeline


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("https://doi.org/10.1109/ISCA59077.2024.00078", "10.1109/isca59077.2024.00078"),
        ("https://dl.acm.org/doi/10.1145/3600006.3613139", "10.1145/3600006.3613139"),
        ("https://dl.acm.org/doi/pdf/10.1145/3600006.3613139", "10.1145/3600006.3613139"),
        ("https://dl.acm.org/doi/abs/10.1145/3600006.3613139", "10.1145/3600006.3613139"),
        ("https://link.springer.com/article/10.1007/s11263-021-01453-z", "10.1007/s11263-021-01453-z"),
        ("https://onlinelibrary.wiley.com/doi/full/10.1002/aaai.12118", "10.1002/aaai.12118"),
        ("https://www.sciencedirect.com/science/article/pii/S0004370221000862", None),
        ("https://www.thelancet.com/journals/lancet/article/PIIS0140-6736(20)30183-5/fulltext", None),
        ("https://doi.org/10.1016/S0140-6736(20)30183-5", "10.1016/s0140-6736(20)30183-5"),
        ("doi:10.1145/3600006.3613139", "10.1145/3600006.3613139"),
        ("doi:10.5555/example(1)", "10.5555/example(1)"),
        ("(see doi:10.5555/example(1)).", None),
        ("10.1145/3600006.3613139.", "10.1145/3600006.3613139"),
        ("https://example.com/search?ref=10.1145/3600006.3613139", None),
        ("https://example.com/item?doi=10.1145%2F3600006.3613139", "10.1145/3600006.3613139"),
        ("https://ieeexplore.ieee.org/document/10609634", None),
        ("https://www.biorxiv.org/content/10.1101/2020.01.01.123456v1.full.pdf", "10.1101/2020.01.01.123456"),
        ("https://www.medrxiv.org/content/10.1101/2021.03.04.21252528v2", "10.1101/2021.03.04.21252528"),
        ("https://www.biorxiv.org/content/10.1101/2020.01.01.123456v3.full", "10.1101/2020.01.01.123456"),
        ("https://github.com/org/repo-10.5281/zenodo.123", None),
        ("not a doi", None),
    ],
)
def test_extract_doi(raw, expected):
    assert extract_doi(raw) == expected


def test_arxiv_doi_resolves_without_a_lookup(monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("no network lookup expected")

    monkeypatch.setattr(open_access, "_get_json", boom)
    copy = asyncio.run(resolve_open_copy("10.48550/arXiv.2308.12066"))
    assert copy.arxiv_id == "2308.12066"


def test_page_identifiers_from_meta_and_embedded_json():
    head = (
        '<head><meta name="citation_title" content="X">'
        "<meta content='10.1145/3600006.3613139' name='citation_doi'>"
        '<meta name="citation_arxiv_id" content="2308.12066v2"></head>'
    )
    assert extract_page_identifiers(head) == ("10.1145/3600006.3613139", "2308.12066v2")
    spa = '<script>xplGlobal.document.metadata={"title":"T","doi":"10.1109/ISCA59077.2024.00078"};</script>'
    assert extract_page_identifiers(spa) == ("10.1109/isca59077.2024.00078", None)
    assert extract_page_identifiers("<html><body>nothing</body></html>") == (None, None)
    # A page whose JSON also lists references names several DOIs: don't guess.
    refs = '{"doi":"10.1109/ISCA59077.2024.00078","references":[{"doi":"10.1145/3600006.3613139"}]}'
    assert extract_page_identifiers(refs) == (None, None)
    # The same DOI repeated is still one DOI.
    assert extract_page_identifiers(spa + spa)[0] == "10.1109/isca59077.2024.00078"


def _stub_lookups(monkeypatch, responses):
    """Serve canned API JSON keyed by service; an Exception value is raised."""
    calls = []

    async def fake_get_json(session, url, params, headers):
        service = "openalex" if "openalex" in url else "semantic_scholar"
        calls.append(service)
        value = responses.get(service)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(open_access, "_get_json", fake_get_json)
    return calls


DOI = "10.1109/isca59077.2024.00078"


def test_openalex_arxiv_id_wins(monkeypatch):
    _stub_lookups(monkeypatch, {"openalex": {
        "title": "Pre-gated MoE",
        "ids": {"doi": f"https://doi.org/{DOI}", "arxiv": "https://arxiv.org/abs/2308.12066"},
        "best_oa_location": {"pdf_url": "https://zenodo.org/x.pdf"},
    }})
    copy = asyncio.run(resolve_open_copy(DOI))
    assert (copy.source, copy.arxiv_id, copy.title) == ("openalex", "2308.12066", "Pre-gated MoE")


def test_openalex_arxiv_location_without_id(monkeypatch):
    _stub_lookups(monkeypatch, {"openalex": {"ids": {}, "locations": [
        {"landing_page_url": f"https://doi.org/{DOI}", "is_oa": False},
        {"landing_page_url": "http://arxiv.org/abs/2308.12066", "is_oa": True},
    ]}})
    assert asyncio.run(resolve_open_copy(DOI)).arxiv_id == "2308.12066"


def test_openalex_oa_pdf_but_not_the_publisher_doi(monkeypatch):
    _stub_lookups(monkeypatch, {"openalex": {"ids": {}, "best_oa_location": {
        "landing_page_url": f"https://doi.org/{DOI}", "pdf_url": None,
    }, "locations": [
        {"landing_page_url": "https://repo.example.edu/item/7", "pdf_url": "https://repo.example.edu/7.pdf", "is_oa": True},
    ]}})
    copy = asyncio.run(resolve_open_copy(DOI))
    assert (copy.arxiv_id, copy.url) == ("", "https://repo.example.edu/7.pdf")


def test_publisher_hosted_oa_pdf_is_an_open_copy(monkeypatch):
    acm = "10.1145/3600006.3613139"
    pdf = f"https://dl.acm.org/doi/pdf/{acm}"
    _stub_lookups(monkeypatch, {"openalex": {"ids": {}, "best_oa_location": {"pdf_url": pdf, "is_oa": True}}})
    assert asyncio.run(resolve_open_copy(acm)).url == pdf


def test_semantic_scholar_used_when_openalex_fails_or_has_nothing(monkeypatch):
    s2 = {"title": "T", "externalIds": {"ArXiv": "2308.12066"}}
    calls = _stub_lookups(monkeypatch, {"openalex": RuntimeError("429"), "semantic_scholar": s2})
    assert asyncio.run(resolve_open_copy(DOI)).source == "semantic_scholar"
    assert calls == ["openalex", "semantic_scholar"]

    calls = _stub_lookups(monkeypatch, {"openalex": {"ids": {}, "locations": []}, "semantic_scholar": s2})
    assert asyncio.run(resolve_open_copy(DOI)).arxiv_id == "2308.12066"


def test_no_open_copy_anywhere(monkeypatch):
    _stub_lookups(monkeypatch, {
        "openalex": None,
        "semantic_scholar": {"externalIds": {"DOI": DOI}, "openAccessPdf": {"url": f"https://doi.org/{DOI}"}},
    })
    assert asyncio.run(resolve_open_copy(DOI)) is None


def test_disabled_by_config(monkeypatch):
    calls = _stub_lookups(monkeypatch, {})
    assert asyncio.run(resolve_open_copy(DOI, {"enabled": False})) is None
    assert calls == []


# --- ingest_paper integration -------------------------------------------------


class _Knowledge:
    def __init__(self):
        self.entries = []

    def add(self, entry):
        self.entries.append(entry)


class _Digest:
    def record(self, **kwargs):
        pass


def _pipe(index=None):
    pipe = ResearchPipeline.__new__(ResearchPipeline)
    pipe._url_index = dict(index or {})
    pipe.knowledge = _Knowledge()
    pipe.digest = _Digest()
    return pipe


def _result(url, title="Paper", content="Full paper body " * 50):
    return FetchResult(url=url, title=title, content=content, format=ContentFormat.HTML, metadata={})


def _patch(monkeypatch, *, copy=None, fetch_url=None, fetch_arxiv=None):
    log = {"resolve": [], "fetch_url": [], "fetch_arxiv": []}

    async def fake_resolve(doi, cfg=None):
        log["resolve"].append(doi)
        return copy(doi) if callable(copy) else copy

    async def fake_fetch_url(url, readability_fallback=None):
        log["fetch_url"].append(url)
        if fetch_url is None:
            raise AssertionError(f"unexpected fetch_url({url})")
        return await fetch_url(url)

    async def fake_fetch_arxiv(arxiv_id):
        log["fetch_arxiv"].append(arxiv_id)
        if fetch_arxiv is None:
            return _result(f"https://arxiv.org/html/{arxiv_id}")
        return await fetch_arxiv(arxiv_id)

    monkeypatch.setattr(pipeline, "resolve_open_copy", fake_resolve)
    monkeypatch.setattr(pipeline, "fetch_url", fake_fetch_url)
    monkeypatch.setattr(sources, "fetch_arxiv", fake_fetch_arxiv)
    return log


def test_doi_url_ingests_the_arxiv_copy_and_dedups_by_doi(monkeypatch):
    pipe = _pipe()
    log = _patch(monkeypatch, copy=OpenCopy(doi=DOI, source="openalex", arxiv_id="2308.12066"))

    entry_id = asyncio.run(pipe.ingest_paper("https://doi.org/10.1109/ISCA59077.2024.00078"))

    assert log["fetch_arxiv"] == ["2308.12066"] and log["fetch_url"] == []
    entry = pipe.knowledge.entries[0]
    assert entry.source == "https://arxiv.org/abs/2308.12066"
    assert entry.metadata["doi"] == DOI and entry.metadata["open_copy_via"] == "openalex"
    # Any other URL carrying the same DOI is a duplicate, with no new lookup.
    again = asyncio.run(pipe.ingest_paper(f"https://dl.acm.org/doi/pdf/{DOI.upper()}"))
    assert again == entry_id and len(pipe.knowledge.entries) == 1 and log["resolve"] == [DOI]


def test_doi_resolving_to_an_existing_arxiv_entry_is_a_duplicate(monkeypatch):
    pipe = _pipe({"https://arxiv.org/abs/2308.12066": "existing"})
    log = _patch(monkeypatch, copy=OpenCopy(doi=DOI, source="openalex", arxiv_id="2308.12066"))

    assert asyncio.run(pipe.ingest_paper(f"doi:{DOI}")) == "existing"
    assert log["fetch_arxiv"] == [] and pipe.knowledge.entries == []
    assert pipe._url_index[f"https://doi.org/{DOI}"] == "existing"


def test_open_access_pdf_is_fetched_instead_of_publisher(monkeypatch):
    pipe = _pipe()

    async def fetch(url):
        return _result(url, title="")

    log = _patch(monkeypatch, fetch_url=fetch, copy=OpenCopy(
        doi=DOI, source="openalex", url="https://repo.example.edu/7.pdf", title="Pre-gated MoE",
    ))
    asyncio.run(pipe.ingest_paper(f"https://ieeexplore.ieee.org/stamp/{DOI}"))

    assert log["fetch_url"] == ["https://repo.example.edu/7.pdf"]
    entry = pipe.knowledge.entries[0]
    assert entry.source == f"https://doi.org/{DOI}" and entry.title == "Pre-gated MoE"


def test_failed_open_copy_falls_back_to_the_publisher_page(monkeypatch):
    pipe = _pipe()

    async def fetch(url):
        if "repo.example.edu" in url:
            raise RuntimeError("timeout")
        return _result(url)

    log = _patch(monkeypatch, fetch_url=fetch, copy=OpenCopy(
        doi=DOI, source="openalex", url="https://repo.example.edu/7.pdf",
    ))
    asyncio.run(pipe.ingest_paper(f"doi:{DOI}"))
    assert log["fetch_url"] == ["https://repo.example.edu/7.pdf", f"https://doi.org/{DOI}"]


def test_failed_arxiv_copy_falls_back_to_the_publisher_page(monkeypatch):
    pipe = _pipe()

    async def broken_arxiv(arxiv_id):
        raise RuntimeError("arXiv 503")

    async def fetch(url):
        return _result(url)

    log = _patch(
        monkeypatch, fetch_url=fetch, fetch_arxiv=broken_arxiv,
        copy=OpenCopy(doi=DOI, source="openalex", arxiv_id="2308.12066"),
    )
    entry_id = asyncio.run(pipe.ingest_paper(f"https://doi.org/{DOI}"))
    assert log["fetch_arxiv"] == ["2308.12066"] and log["fetch_url"] == [f"https://doi.org/{DOI}"]
    assert pipe.knowledge.entries[0].source == f"https://doi.org/{DOI}"
    assert pipe._url_index[f"https://doi.org/{DOI}"] == entry_id


def test_blocked_publisher_with_no_open_copy_names_the_doi(monkeypatch):
    pipe = _pipe()

    async def fetch(url):
        raise FetchNoContentError(f"{url} returned a bot challenge page, not paper text.", url=url)

    _patch(monkeypatch, fetch_url=fetch, copy=None)
    with pytest.raises(FetchNoContentError, match=f"No usable open-access copy found for DOI {DOI}"):
        asyncio.run(pipe.ingest_paper(f"https://doi.org/{DOI}"))
    assert pipe.knowledge.entries == []


def test_blocked_page_declaring_a_doi_is_ingested_via_that_doi(monkeypatch):
    pipe = _pipe()
    page = f'<html><head><meta name="citation_doi" content="{DOI}"></head><body>Enable JavaScript</body></html>'

    async def fetch(url):
        raise FetchNoContentError("challenge", url=url, page_html=page)

    log = _patch(monkeypatch, fetch_url=fetch, copy=OpenCopy(doi=DOI, source="openalex", arxiv_id="2308.12066"))
    url = "https://publisher.example.com/article/123"
    entry_id = asyncio.run(pipe.ingest_paper(url))

    assert log["fetch_url"] == [url] and log["fetch_arxiv"] == ["2308.12066"]
    assert pipe._url_index[url] == entry_id == pipe._url_index[f"https://doi.org/{DOI}"]


def test_recovery_happens_once(monkeypatch):
    # Both pages are blocked and each declares the other's DOI: no loop.
    pipe = _pipe()
    other = "10.5555/other.1"

    async def fetch(url):
        declared = other if "publisher" in url else DOI
        raise FetchNoContentError("challenge", url=url, page_html=f'<meta name="citation_doi" content="{declared}">')

    log = _patch(monkeypatch, fetch_url=fetch, copy=None)
    with pytest.raises(FetchNoContentError):
        asyncio.run(pipe.ingest_paper("https://publisher.example.com/article/123"))
    assert log["fetch_url"] == ["https://publisher.example.com/article/123", f"https://doi.org/{other}"]
