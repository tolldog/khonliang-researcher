"""bug_khonliang-researcher_8f9c7842: a fetch that returns HTTP 200 but no
paper text (bot challenge / JS shell, empty body) must fail visibly instead of
being stored and distilled as an empty entry."""

import asyncio

import pytest

from researcher import fetcher, pipeline, sources
from researcher.fetcher import FetchResult
from researcher.parser import PaperReference
from researcher.pipeline import ResearchPipeline

# Body IEEE Xplore served for https://ieeexplore.ieee.org/document/10609634.
IEEE_CHALLENGE = """<html><head><title></title></head><body>
<noscript>JavaScript is disabled</noscript>
<p>In order to continue, we need to verify that you’re not a robot.
This requires JavaScript. Enable JavaScript and then reload the page.</p>
</body></html>"""


def _serve(monkeypatch, responses):
    """Patch aiohttp so GET url returns (content_type, body) from responses."""

    class FakeResponse:
        def __init__(self, url):
            self.status = 200
            self.headers = {"Content-Type": responses[url][0]}
            self._body = responses[url][1]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def raise_for_status(self):
            return None

        async def text(self):
            return self._body

        async def read(self):
            return self._body.encode()

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def get(self, url, timeout):
            return FakeResponse(url)

    monkeypatch.setattr(fetcher.aiohttp, "ClientSession", FakeSession)


def test_challenge_page_raises_no_content(monkeypatch):
    url = "https://ieeexplore.ieee.org/document/10609634"
    _serve(monkeypatch, {url: ("text/html", IEEE_CHALLENGE)})
    with pytest.raises(fetcher.FetchNoContentError) as ei:
        asyncio.run(fetcher.fetch_url(url))
    assert "bot-challenge" in str(ei.value)
    assert ei.value.url == url
    # Subclass of FetchBlockedError so existing blocked-fetch handling applies.
    assert isinstance(ei.value, fetcher.FetchBlockedError)


def test_empty_body_raises_no_content(monkeypatch):
    url = "https://example.com/empty"
    _serve(monkeypatch, {url: ("text/html", "<html><body>  </body></html>")})
    with pytest.raises(fetcher.FetchNoContentError, match="no extractable text"):
        asyncio.run(fetcher.fetch_url(url))


def test_article_mentioning_javascript_is_kept(monkeypatch):
    url = "https://blog.example.com/post"
    body = "<html><body><article>" + (
        "Some sites tell readers to enable JavaScript before showing content. "
        * 30
    ) + "</article></body></html>"
    _serve(monkeypatch, {url: ("text/html", body)})
    result = asyncio.run(fetcher.fetch_url(url))
    assert "enable JavaScript" in result.content


def test_short_post_with_comment_widget_noscript_is_kept(monkeypatch):
    url = "https://blog.example.com/release-notes"
    body = (
        "<html><body><p>Release 1.2 adds faster model loading and fixes the "
        "context overflow.</p><div id='disqus_thread'></div><noscript>Please "
        "enable JavaScript to view the comments powered by Disqus.</noscript>"
        "</body></html>"
    )
    _serve(monkeypatch, {url: ("text/html", body)})
    result = asyncio.run(fetcher.fetch_url(url))
    assert "Release 1.2" in result.content
    assert "Disqus" not in result.content


def test_js_app_shell_is_rejected(monkeypatch):
    url = "https://app.example.com/paper/1"
    body = (
        "<html><body><noscript>You need to enable JavaScript to run this app."
        "</noscript><div id='root'></div></body></html>"
    )
    _serve(monkeypatch, {url: ("text/html", body)})
    with pytest.raises(fetcher.FetchNoContentError):
        asyncio.run(fetcher.fetch_url(url))


def test_challenge_split_across_inline_tags_is_rejected(monkeypatch):
    url = "https://example.com/shell"
    body = "<html><body><p>Enable <b>JavaScript</b> to continue.</p></body></html>"
    _serve(monkeypatch, {url: ("text/html", body)})
    with pytest.raises(fetcher.FetchNoContentError):
        asyncio.run(fetcher.fetch_url(url))


def test_challenge_returned_by_proxy_as_text_is_rejected(monkeypatch):
    url = "https://ieeexplore.ieee.org/document/10609634"
    proxy = "https://r.example/" + url
    _serve(monkeypatch, {
        url: ("text/html", IEEE_CHALLENGE),
        proxy: ("text/plain", "This requires JavaScript. Enable JavaScript and then reload the page."),
    })
    cfg = {"proxy": "https://r.example/{url}", "hosts": ["ieee.org"]}
    with pytest.raises(fetcher.FetchBlockedError, match="readability-proxy"):
        asyncio.run(fetcher.fetch_url(url, readability_fallback=cfg))


def test_cloudflare_interstitial_is_rejected(monkeypatch):
    url = "https://papers.example.com/abs/1"
    body = (
        "<html><head><title>Just a moment...</title></head><body>"
        "<h1>papers.example.com</h1><h2>Checking if the site connection is secure</h2>"
        "<p>papers.example.com needs to review the security of your connection "
        "before proceeding.</p><p>Enable JavaScript and cookies to continue</p>"
        "<div>Ray ID: 8f1c2d3e4a5b6c7d</div><div>Performance &amp; security by Cloudflare</div>"
        "</body></html>"
    )
    _serve(monkeypatch, {url: ("text/html", body)})
    with pytest.raises(fetcher.FetchNoContentError):
        asyncio.run(fetcher.fetch_url(url))


def test_short_article_mentioning_javascript_is_kept(monkeypatch):
    url = "https://blog.example.com/js-gates"
    body = "<html><body><article>" + (
        "Some sites tell readers to enable JavaScript before showing content, "
        "which breaks scripted fetchers and archive tools. This post measures "
        "how often that happens across ten thousand research pages, and which "
        "publishers serve a usable abstract without scripts. Results: most "
        "preprint servers do, most commercial publishers do not, and a DOI "
        "lookup finds an open copy for the majority of the rest."
    ) + "</article></body></html>"
    _serve(monkeypatch, {url: ("text/html", body)})
    result = asyncio.run(fetcher.fetch_url(url))
    assert "ten thousand research pages" in result.content


def test_short_genuine_page_is_kept(monkeypatch):
    url = "https://example.com/note"
    _serve(monkeypatch, {url: ("text/html", "<html><body><p>A short note about caching.</p></body></html>")})
    result = asyncio.run(fetcher.fetch_url(url))
    assert result.content == "A short note about caching."


def test_challenge_page_retried_through_readability_proxy(monkeypatch):
    url = "https://ieeexplore.ieee.org/document/10609634"
    proxy = "https://r.example/" + url
    _serve(monkeypatch, {
        url: ("text/html", IEEE_CHALLENGE),
        proxy: ("text/markdown", "# Pre-gated MoE\n\nFull paper text."),
    })
    cfg = {"proxy": "https://r.example/{url}", "hosts": ["ieee.org"]}
    result = asyncio.run(fetcher.fetch_url(url, readability_fallback=cfg))
    assert result.url == url
    assert "Full paper text." in result.content
    assert result.metadata["fetched_via"] == "readability_fallback"


def test_empty_arxiv_content_raises_instead_of_returning_none(monkeypatch):
    pipe = ResearchPipeline.__new__(ResearchPipeline)
    pipe._url_index = {}

    async def fake_fetch_arxiv(url):
        return FetchResult(url="https://arxiv.org/abs/2308.12066", title="", content="  ")

    monkeypatch.setattr(sources, "fetch_arxiv", fake_fetch_arxiv)
    with pytest.raises(fetcher.FetchNoContentError, match="no extractable text"):
        asyncio.run(pipe.ingest_paper("https://arxiv.org/abs/2308.12066"))


def test_batch_reports_failed_urls_and_stores_nothing_for_them(monkeypatch):
    pipe = ResearchPipeline.__new__(ResearchPipeline)
    pipe._url_index = {}
    stored = []
    pipe.knowledge = type("K", (), {"add": lambda self, e: stored.append(e)})()
    pipe.digest = type("D", (), {"record": lambda self, **kw: None})()

    bad = "https://ieeexplore.ieee.org/document/10609634"
    good = "https://example.com/paper"

    async def fake_fetch_url(url, readability_fallback=None):
        if url == bad:
            raise fetcher.FetchNoContentError("blocked shell", url=url)
        return FetchResult(url=url, title="Paper", content="Body text " * 50)

    monkeypatch.setattr(pipeline, "fetch_url", fake_fetch_url)

    failures = []
    ids = asyncio.run(pipe.ingest_papers_from_list(
        [PaperReference(title="", url=bad), PaperReference(title="", url=good)],
        failures=failures,
    ))

    assert len(ids) == 1
    assert [e.source for e in stored] == [good]
    assert [(u, type(e)) for u, e in failures] == [(bad, fetcher.FetchNoContentError)]
