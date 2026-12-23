"""Site source adapters and the citation_pdf_url swap
(fr_khonliang-researcher_2853db35, step 3)."""

import asyncio

import pytest

from researcher import fetcher, pipeline, sources
from researcher.fetcher import ContentFormat, FetchResult, citation_pdf_url, iter_meta
from researcher.pipeline import ResearchPipeline
from researcher.sources import disabled_adapters, match_source


@pytest.mark.parametrize(
    "url, adapter, canonical, target",
    [
        ("https://arxiv.org/pdf/2308.12066v2", "arxiv", "https://arxiv.org/abs/2308.12066v2", "2308.12066v2"),
        ("https://huggingface.co/papers/2308.12066", "huggingface_papers", "https://arxiv.org/abs/2308.12066", "2308.12066"),
        ("https://huggingface.co/Qwen/Qwen3.5-9B", "huggingface_cards",
         "https://huggingface.co/Qwen/Qwen3.5-9B", "https://huggingface.co/Qwen/Qwen3.5-9B/raw/main/README.md"),
        ("https://huggingface.co/Qwen/Qwen3.5-9B/tree/main?x=1", "huggingface_cards",
         "https://huggingface.co/Qwen/Qwen3.5-9B", "https://huggingface.co/Qwen/Qwen3.5-9B/raw/main/README.md"),
        ("https://huggingface.co/datasets/allenai/c4", "huggingface_cards",
         "https://huggingface.co/datasets/allenai/c4", "https://huggingface.co/datasets/allenai/c4/raw/main/README.md"),
        ("https://huggingface.co/org/model/blob/v2.0/config.json", "huggingface_cards",
         "https://huggingface.co/org/model", "https://huggingface.co/org/model/raw/v2.0/README.md"),
    ],
)
def test_adapter_matches(url, adapter, canonical, target):
    m = match_source(url)
    assert (m.adapter.name, m.canonical_url, m.target) == (adapter, canonical, target)


@pytest.mark.parametrize("url", [
    "https://huggingface.co/docs/transformers/index",
    "https://huggingface.co/blog/some-post",
    "https://huggingface.co/papers",
    "https://huggingface.co/Qwen",
    "https://huggingface.co/terms-of-service/2024",
    "https://evil.example.com/huggingface.co/Qwen/Qwen3.5-9B",
    "https://www.usenix.org/conference/osdi24/presentation/fu",
])
def test_no_adapter(url):
    assert match_source(url) is None


def test_disabled_adapters():
    assert match_source("https://huggingface.co/Qwen/Qwen3.5-9B", {"huggingface_cards"}) is None
    assert match_source("https://huggingface.co/papers/2308.12066", {"huggingface_papers"}) is None
    assert match_source("https://huggingface.co/papers/2308.12066").adapter.name == "huggingface_papers"
    assert disabled_adapters({"disabled": ["HuggingFace_Cards", " arxiv ", 3]}) == {"huggingface_cards", "arxiv"}
    assert disabled_adapters({"disabled": "arxiv"}) == {"arxiv"}
    assert disabled_adapters(None) == disabled_adapters({"disabled": 7}) == frozenset()


def test_meta_parsing_accepts_unquoted_attributes():
    html = (
        '<meta content="One Cannot Stand for Everyone" name=citation_title>'
        '<meta content="https://aclanthology.org/2023.acl-long.1.pdf" name=citation_pdf_url>'
        "<meta name='citation_doi' content='10.18653/v1/2023.acl-long.1'>"
    )
    assert dict(iter_meta(html))["citation_doi"] == "10.18653/v1/2023.acl-long.1"
    assert dict(iter_meta("<meta name=citation_doi content=10.18653/v1/2023.acl-long.1/>"))[
        "citation_doi"] == "10.18653/v1/2023.acl-long.1"
    assert citation_pdf_url(html, "https://aclanthology.org/2023.acl-long.1/") == \
        "https://aclanthology.org/2023.acl-long.1.pdf"


@pytest.mark.parametrize("declared, page, expected", [
    ("/system/files/osdi24-fu.pdf", "https://www.usenix.org/conference/osdi24/presentation/fu",
     "https://www.usenix.org/system/files/osdi24-fu.pdf"),
    ("https://usenix.org/x.pdf", "https://www.usenix.org/p", "https://usenix.org/x.pdf"),
    ("https://evil.example.com/x.pdf", "https://www.usenix.org/p", None),
    ("https://other.ac.uk/x.pdf", "https://www.ox.ac.uk/p", None),
    ("https://b.github.io/x.pdf", "https://a.github.io/p", None),
    ("https://internal.usenix.org/x.pdf", "https://www.usenix.org/p", None),
    ("http://10.0.0.1/x.pdf", "http://192.168.0.1/p", None),
    ("javascript:alert(1)", "https://www.usenix.org/p", None),
    ("https://user:pw@www.usenix.org/x.pdf", "https://www.usenix.org/p", None),
])
def test_citation_pdf_url_same_site_only(declared, page, expected):
    assert citation_pdf_url(f'<meta name="citation_pdf_url" content="{declared}">', page) == expected


def test_openreview_browser_check_is_not_paper_text():
    text = (
        "Verifying your browser | OpenReview\n\nVerifying your browser\n"
        "OpenReview is checking that this request comes from a real browser. "
        "This usually takes a few seconds."
    )
    assert fetcher._no_content_reason(text) == "a bot-challenge / JavaScript-required page"


# --- ingest_paper integration -------------------------------------------------


class _Knowledge:
    def __init__(self):
        self.entries = []

    def add(self, entry):
        self.entries.append(entry)


class _Digest:
    def record(self, **kwargs):
        pass


def _pipe(config=None):
    pipe = ResearchPipeline.__new__(ResearchPipeline)
    pipe._url_index = {}
    pipe.knowledge = _Knowledge()
    pipe.digest = _Digest()
    if config is not None:
        pipe.config = config
    return pipe


LANDING = "https://www.usenix.org/conference/osdi24/presentation/fu"
PDF = "https://www.usenix.org/system/files/osdi24-fu.pdf"


def _serve(monkeypatch, pages):
    calls = []

    async def fake_fetch_url(url, readability_fallback=None):
        calls.append(url)
        value = pages[url]
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(pipeline, "fetch_url", fake_fetch_url)
    monkeypatch.setattr(sources, "fetch_url", fake_fetch_url)
    return calls


def _landing(words=200):
    return FetchResult(
        url=LANDING, title="ServerlessLLM", content="abstract " * words,
        format=ContentFormat.HTML, metadata={"source": "web", "citation_pdf_url": PDF},
    )


def _pdf(words=8000):
    return FetchResult(url=PDF, title="", content="body " * words, format=ContentFormat.PDF, metadata={"source": "web"})


async def _ingest_entry(monkeypatch, pages, config=None):
    _serve(monkeypatch, pages)
    pipe = _pipe(config)
    await pipe.ingest_paper(LANDING)
    return pipe.knowledge.entries[0]


def test_abstract_landing_page_is_swapped_for_declared_pdf(monkeypatch):
    entry = asyncio.run(_ingest_entry(monkeypatch, {LANDING: _landing(), PDF: _pdf()}))
    # Stored under the landing URL (stable dedup key), with the PDF's text.
    assert entry.source == LANDING and entry.title == "ServerlessLLM"
    assert entry.metadata["pdf_url"] == PDF and len(entry.content.split()) == 8000


def test_full_text_landing_page_is_kept(monkeypatch):
    calls = _serve(monkeypatch, {LANDING: _landing(words=5000)})
    asyncio.run(_pipe().ingest_paper(LANDING))
    assert calls == [LANDING]


def test_failed_pdf_keeps_the_landing_page(monkeypatch):
    entry = asyncio.run(_ingest_entry(monkeypatch, {LANDING: _landing(), PDF: RuntimeError("timeout")}))
    assert entry.content.startswith("abstract") and "pdf_url" not in entry.metadata


def test_pdf_swap_can_be_disabled(monkeypatch):
    calls = _serve(monkeypatch, {LANDING: _landing()})
    asyncio.run(_pipe({"fetcher": {"adapters": {"disabled": ["citation_pdf_url"]}}}).ingest_paper(LANDING))
    assert calls == [LANDING]


def test_huggingface_card_ingests_readme_under_repo_url(monkeypatch):
    readme = "https://huggingface.co/Qwen/Qwen3.5-9B/raw/main/README.md"
    calls = _serve(monkeypatch, {readme: FetchResult(
        url=readme, title="", content="# Qwen3.5-9B\n" + "card " * 300,
        format=ContentFormat.MARKDOWN, metadata={"source": "web"},
    )})
    pipe = _pipe()
    entry_id = asyncio.run(pipe.ingest_paper("https://huggingface.co/Qwen/Qwen3.5-9B/tree/main"))

    entry = pipe.knowledge.entries[0]
    assert calls == [readme]
    assert entry.source == "https://huggingface.co/Qwen/Qwen3.5-9B" and entry.metadata["readme_url"] == readme
    assert entry.title == "Qwen/Qwen3.5-9B"
    # Another page of the same repo is a duplicate.
    assert asyncio.run(pipe.ingest_paper("https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json")) == entry_id
    assert calls == [readme]


def test_huggingface_card_without_readme_falls_back_to_the_page(monkeypatch):
    readme = "https://huggingface.co/org/gated/raw/main/README.md"
    page = "https://huggingface.co/org/gated"
    calls = _serve(monkeypatch, {
        readme: RuntimeError("401"),
        page: FetchResult(url=page, title="org/gated", content="page " * 300,
                          format=ContentFormat.HTML, metadata={"source": "web"}),
    })
    pipe = _pipe()
    asyncio.run(pipe.ingest_paper(page))
    assert calls == [readme, page] and pipe.knowledge.entries[0].source == page


def test_landing_page_metadata_records_declared_pdf(monkeypatch):
    html = (
        '<html><head><title>ServerlessLLM</title>'
        '<meta name="citation_pdf_url" content="/system/files/osdi24-fu.pdf"></head>'
        "<body><p>" + "abstract text " * 120 + "</p></body></html>"
    )

    class _Resp:
        status = 200
        headers = {"Content-Type": "text/html"}
        # Requested via doi.org; redirects landed on the publisher.
        url = "https://www.usenix.org/conference/osdi24/presentation/fu"

        async def text(self):
            return html

        def raise_for_status(self):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    class _Session:
        def __init__(self, *a, **k):
            pass

        def get(self, url, **k):
            return _Resp()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    monkeypatch.setattr(fetcher.aiohttp, "ClientSession", _Session)
    result = asyncio.run(fetcher.fetch_url("https://doi.org/10.5555/osdi24-fu"))
    assert result.metadata["citation_pdf_url"] == PDF
