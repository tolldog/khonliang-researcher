"""Fetch research papers and web content in multiple formats.

Supported formats:
  - HTML: stripped to clean text via BeautifulSoup
  - PDF: text extraction via PyMuPDF (fitz)
  - Markdown: preserved as-is (already text)
  - Plain text: passed through

Format is auto-detected from Content-Type header and URL extension.
"""

import asyncio
import hashlib
import html as html_lib
import io
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qsl, urljoin, urlparse

import aiohttp
from bs4 import BeautifulSoup

from researcher.ocr import DEFAULT_TEXT_THRESHOLD, IMAGE_SUFFIXES, OCR, OCRError, PDF_LOCK

logger = logging.getLogger(__name__)


class ContentFormat(str, Enum):
    HTML = "html"
    PDF = "pdf"
    IMAGE = "image"
    MARKDOWN = "markdown"
    TEXT = "text"
    UNKNOWN = "unknown"


@dataclass
class FetchResult:
    url: str
    title: str
    content: str
    format: ContentFormat = ContentFormat.UNKNOWN
    metadata: dict = field(default_factory=dict)
    fetched_at: float = field(default_factory=time.time)


@dataclass
class SearchResult:
    arxiv_id: str
    title: str
    authors: list
    abstract: str
    url: str


_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")


def _brotli_supported() -> bool:
    """True iff aiohttp can decode ``br`` content-encoding here — i.e. ``Brotli``
    or ``brotlicffi`` is importable.

    We only advertise ``br`` in ``Accept-Encoding`` when we can actually decode
    it. Otherwise a server that honours ``br`` returns a brotli body aiohttp
    can't read, and the fetch fails on every brotli-serving blog
    (bug_khonliang-researcher_e5ad3234). ``Brotli`` is a declared dependency, so
    this is normally True; the gate is the safety net for environments where the
    wheel didn't install (e.g. an unmigrated deploy).
    """
    for mod in ("brotli", "brotlicffi"):
        try:
            __import__(mod)
            return True
        except Exception:
            # Not just ImportError: a present-but-broken wheel (bad .so, platform
            # mismatch) can raise OSError/other at import. This runs at module
            # import (``_ACCEPT_ENCODING`` is computed eagerly), so anything
            # uncaught here would take down the whole fetcher module. Treat any
            # import failure as "br unavailable" and fall back to gzip/deflate.
            continue
    return False


_ACCEPT_ENCODING = "gzip, deflate, br" if _brotli_supported() else "gzip, deflate"

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": _ACCEPT_ENCODING,
    # Modern Chrome client-hints + Sec-Fetch-* set. Some Cloudflare-
    # fronted hosts (Substack and others) return 403 to UA strings
    # that aren't accompanied by these headers — the fingerprint
    # mismatch flags the request as scripted (bug_researcher_06622a22).
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Ch-Ua": '"Chromium";v="131", "Not_A Brand";v="24"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"Linux"',
    "Connection": "keep-alive",
}


# Hosts known to consistently 403 even with full browser-fingerprint
# headers (Cloudflare interactive challenge, custom anti-bot, etc.).
# Surfacing a hint at fetch time saves the caller from retrying with
# the same request shape and points them at the WebFetch fallback the
# dogfood that filed bug_researcher_06622a22 used to work around it.
_KNOWN_BLOCKED_HOSTS = frozenset({
    "substack.com",
})


def _is_known_blocked_host(host: str) -> bool:
    """True if ``host`` (or its parent suffix) is a known anti-bot source."""
    h = host.lower()
    return any(h == known or h.endswith("." + known) for known in _KNOWN_BLOCKED_HOSTS)


# How much of a blocked/empty page's HTML to keep on the exception for DOI
# extraction; metadata lives in <head>, so the start of the page is enough.
_PAGE_HTML_KEEP_CHARS = 256_000


class FetchBlockedError(RuntimeError):
    """The remote rejected the request despite a browser fingerprint.

    Raised on 403 from any host, and on any 4xx/5xx from a host listed
    in :data:`_KNOWN_BLOCKED_HOSTS` (those have a track record of
    returning generic 4xx/5xx challenge pages, not always 403). Lets
    callers distinguish "site refuses scripted access" from generic
    transport failures and fall back to a browser-driven fetcher
    (WebFetch, etc.) piped into ``ingest_file``.

    ``url`` is the URL that was actually blocked — which, for a resolved
    shortlink, is the final target, not the original shortlink. The
    ``fetch_url`` readability fallback keys its host-allowlist check and proxy
    on this so a shortlink that lands on a blocked host still triggers it.
    """

    def __init__(
        self, message: str, *, url: "str | None" = None, page_html: str = "",
    ):
        super().__init__(message)
        self.url = url
        # The blocked page's HTML (capped), when one was read. ``ingest_paper``
        # looks for a DOI in its metadata to find an open copy.
        self.page_html = page_html[:_PAGE_HTML_KEEP_CHARS]


class FetchNoContentError(FetchBlockedError):
    """The fetch succeeded at the HTTP level but produced no paper text.

    Raised when conversion yields no text at all (image-only PDF, empty body)
    or when a short HTML page is a bot challenge / JavaScript-required shell
    (IEEE Xplore, Cloudflare interstitials), which returns HTTP 200
    (bug_khonliang-researcher_8f9c7842). Subclasses :class:`FetchBlockedError`
    so ``fetch_url`` tries the readability proxy where configured, and callers
    that already route blocked fetches to ``ingest_url_with_body`` keep working.
    """


# Phrases that mark a challenge / JS-required shell instead of content. Matched
# case-insensitively on whitespace-normalized text, in any format (a readability
# proxy can hand back the shell as markdown or plain text). A short page is a
# shell when, after dropping the sentences that contain a marker, fewer than
# _SHELL_MAX_OTHER_WORDS words remain: IEEE leaves 0, a Cloudflare interstitial
# ~20, while a short article that mentions JavaScript keeps its other sentences.
_CHALLENGE_MARKERS = (
    "enable javascript",
    "javascript is disabled",
    "javascript is required",
    "requires javascript",
    "please turn javascript on",
    "verify that you're not a robot",
    "verify you are human",
    "verify you are a human",
    "checking your browser",
    "checking if the site connection is secure",
    "verifying your browser",
    "verify your browser",
    "challenge verification required",
)
_CHALLENGE_MAX_WORDS = 150
_SHELL_MAX_OTHER_WORDS = 25
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _no_content_reason(content: str) -> "str | None":
    """Why ``content`` is not usable paper text, or ``None`` if it is."""
    words = content.split()
    if not words:
        return "no extractable text"
    if len(words) > _CHALLENGE_MAX_WORDS:
        return None
    normalized = " ".join(words).lower().replace("\u2019", "'")
    sentences = _SENTENCE_SPLIT_RE.split(normalized)
    other = [s for s in sentences if not any(m in s for m in _CHALLENGE_MARKERS)]
    if len(other) == len(sentences):
        return None
    if sum(len(s.split()) for s in other) < _SHELL_MAX_OTHER_WORDS:
        return "a bot-challenge / JavaScript-required page"
    return None


_LINKEDIN_REDIRECT_PAGE_KEY = "d_shortlink_frontend_external_link_redirect_interstitial"
_MAX_SHORTLINK_REDIRECTS = 3


_META_TAG_RE = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
# Quoted or bare attribute values: ACL Anthology writes name=citation_pdf_url.
_META_ATTR_RE = re.compile(r"""([\w.:-]+)\s*=\s*("[^"]*"|'[^']*'|[^\s"'>]+)""")


def iter_meta(html: str):
    """Yield ``(name, content)`` for each ``<meta>`` tag in ``html``; ``name``
    is the lowercased ``name`` or ``property`` attribute."""
    for tag in _META_TAG_RE.findall(html or ""):
        attrs = {}
        for key, value in _META_ATTR_RE.findall(tag):
            if value[:1] in "\"'":
                value = value[1:-1]
            elif value.endswith("/") and tag.rstrip(">").rstrip().endswith(value):
                # Bare value right before a self-closing "/>": the slash is markup.
                value = value[:-1]
            attrs[key.lower()] = html_lib.unescape(value)
        name = (attrs.get("name") or attrs.get("property") or "").lower()
        if name:
            yield name, attrs.get("content", "").strip()


def citation_pdf_url(html: str, page_url: str) -> Optional[str]:
    """The ``citation_pdf_url`` a landing page declares (Highwire metadata,
    used by USENIX, ACL Anthology, PMLR and most journal platforms), resolved
    against ``page_url``. Only a URL on the same host (``www.`` aside) is
    returned, so a page can't point the fetcher at another host."""
    for name, content in iter_meta(html):
        if name != "citation_pdf_url" or not content:
            continue
        pdf = urljoin(page_url, content)
        parsed = urlparse(pdf)
        if parsed.scheme not in ("http", "https") or parsed.username or parsed.password:
            return None
        return pdf if _same_site(parsed.hostname or "", urlparse(page_url).hostname or "") else None
    return None


def _declared_paper_metadata(html: str, final_url: str, url: str) -> dict:
    """Paper metadata a page declares in ``<meta>`` tags: ``citation_pdf_url``
    (see :func:`citation_pdf_url`), ``citation_title``, and the page's own
    ``page_doi`` / ``page_arxiv_id``. Used by ``ingest_paper`` to swap in the
    PDF and to recognise a paper already stored under another URL."""
    from researcher.open_access import extract_page_identifiers  # circular at import time

    metadata = {}
    pdf_url = citation_pdf_url(html, final_url)
    if pdf_url and pdf_url not in (url, final_url):
        metadata["citation_pdf_url"] = pdf_url
    title = next((c.strip() for n, c in iter_meta(html) if n == "citation_title" and c.strip()), "")
    if title:
        metadata["citation_title"] = title
    # Meta tags only: on a page that loaded fine, a DOI in embedded JSON is as
    # likely a cited paper's as the page's own.
    doi, arxiv_id = extract_page_identifiers(html, json_fallback=False)
    if doi:
        metadata["page_doi"] = doi
    if arxiv_id:
        metadata["page_arxiv_id"] = arxiv_id
    return metadata


def _same_site(host_a: str, host_b: str) -> bool:
    """Same host, ignoring a leading ``www.`` (www.usenix.org / usenix.org).

    Deliberately not "same parent domain": shared hosting (*.github.io,
    *.s3.amazonaws.com) and IP literals would make unrelated hosts match.
    """
    def bare(host: str) -> str:
        host = host.lower().rstrip(".")
        return host[4:] if host.startswith("www.") else host

    return bool(host_a) and bare(host_a) == bare(host_b)


def extract_arxiv_id(url_or_id: str) -> Optional[str]:
    """Pull an arxiv ID from a URL or bare ID string."""
    m = _ARXIV_ID_RE.search(url_or_id)
    return m.group(0) if m else None


def is_http_url(url: str) -> bool:
    """True iff ``url`` is an absolute http(s) URL with a hostname.

    The gate for ingest paths that contract on "a URL" — rejects ``file://``,
    bare strings, and scheme-relative inputs that would otherwise pollute the
    knowledge store's ``source``/dedupe index. Also rejects embedded credentials
    (``user:pw@host``) so userinfo can't be persisted/echoed via ``source`` —
    matching ``_fetch_url_direct`` / ``_readability_proxy_url``.
    """
    if not isinstance(url, str):
        return False
    parsed = urlparse(url.strip())
    if parsed.username or parsed.password:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


def safe_url_ref(url: str) -> str:
    """``scheme://host/path`` for logging — drops userinfo + query/fragment.

    Blocked-page URLs commonly carry query tokens / userinfo; logging the raw
    value leaks them. Returns ``<non-http url>`` for anything not absolute
    http(s), matching the sanitization convention in ``_fetch_url_direct``.
    """
    parsed = urlparse(url.strip() if isinstance(url, str) else "")
    if parsed.scheme in ("http", "https") and parsed.hostname:
        return f"{parsed.scheme}://{parsed.hostname.lower()}{parsed.path or ''}"
    return "<non-http url>"


def _extract_linkedin_external_url(html: str, source_url: str = "") -> Optional[str]:
    """Extract the real target from LinkedIn's shortlink interstitial page."""
    soup = BeautifulSoup(html, "html.parser")
    source_host = urlparse(source_url).netloc.lower()
    is_linkedin_source = source_host in {"lnkd.in", "linkedin.com", "www.linkedin.com"}

    page_key = soup.find("meta", attrs={"name": "pageKey"})
    is_redirect = (
        page_key is not None
        and page_key.get("content") == _LINKEDIN_REDIRECT_PAGE_KEY
    )

    link = soup.find("a", attrs={"data-tracking-control-name": "external_url_click"})
    if not link or not link.get("href"):
        return None

    target = str(link["href"]).strip()
    parsed = urlparse(target)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None

    if is_redirect or is_linkedin_source:
        return target
    return None


def _record_shortlink_resolution(metadata: dict, source_url: str) -> None:
    """Record the first caller URL and any intermediate shortlink hops."""
    existing_chain = metadata.get("resolved_chain")
    if isinstance(existing_chain, list):
        chain = [str(item) for item in existing_chain]
    else:
        existing_from = metadata.get("resolved_from")
        chain = [str(existing_from)] if existing_from else []
    metadata["resolved_from"] = source_url
    metadata["resolved_chain"] = [source_url, *chain]
    metadata["shortlink_resolver"] = "linkedin_external_interstitial"


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------

def _detect_format(url: str, content_type: str = "") -> ContentFormat:
    """Detect content format from URL extension and Content-Type header.

    URL extension wins for ambiguous content-types (e.g., text/plain for .md files).
    """
    ct = content_type.lower().split(";")[0].strip()
    url_path = url.lower().split("?")[0].rstrip("/")

    # URL extension is most reliable (servers often miscategorize)
    if url_path.endswith(".pdf"):
        # ...but a .pdf URL the server *explicitly* serves as HTML is an
        # error/challenge page, not a PDF. Trusting the extension here would
        # feed HTML bytes to fitz.open(filetype="pdf") and raise an opaque
        # error instead of a clean fetch. Only override on an explicit HTML
        # Content-Type; ambiguous/empty/text-plain still resolves to PDF so
        # the legitimate "server miscategorizes a real PDF" case is preserved.
        if "html" in ct:
            return ContentFormat.HTML
        return ContentFormat.PDF
    if url_path.endswith(".md"):
        return ContentFormat.MARKDOWN
    if url_path.endswith((".html", ".htm")) or "/html/" in url_path:
        return ContentFormat.HTML
    if url_path.endswith(".txt"):
        return ContentFormat.TEXT

    # Content-Type for URLs without clear extensions
    if "pdf" in ct:
        return ContentFormat.PDF
    if "html" in ct:
        return ContentFormat.HTML
    if "markdown" in ct or "text/x-markdown" in ct:
        return ContentFormat.MARKDOWN
    if ct == "text/plain":
        return ContentFormat.TEXT

    # Default to HTML (most web pages)
    return ContentFormat.HTML


# ---------------------------------------------------------------------------
# Format-specific converters
# ---------------------------------------------------------------------------

def _html_to_text(html: str) -> tuple[str, str]:
    """Convert HTML to clean text. Returns (title, body_text)."""
    soup = BeautifulSoup(html, "html.parser")

    # <noscript> holds fallback text ("enable JavaScript to view comments"),
    # never content; keeping it would trip the challenge-page check on short
    # posts with a comment widget.
    for tag in soup.find_all(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()

    title = ""
    title_tag = soup.find("title")
    if title_tag:
        title = title_tag.get_text(strip=True)

    article = soup.find("article") or soup.find("main") or soup.body or soup
    text = article.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return title, text


def _pdf_text_layers(pdf_bytes: bytes, threshold: int) -> tuple[str, list[str], list[int]]:
    import fitz

    with PDF_LOCK, fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        title = doc.metadata.get("title", "") or ""
        pages = [page.get_text("text") for page in doc]
    sparse = [i for i, text in enumerate(pages, start=1) if _below_threshold(text, threshold)]
    return title, pages, sparse


def _below_threshold(text: str, threshold: int) -> bool:
    for char in text:
        if char.isalnum():
            threshold -= 1
            if threshold == 0:
                return False
    return True


def _join_pdf_pages(pages: list[str]) -> str:
    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(text for text in pages if text.strip()))


def _ocr_provenance(page_no: int, result: dict) -> dict:
    info = {
        "page_no": page_no, "source": "ocr", "model": result["model"],
        "script_hint": result["script_hint"], "needs_review": result["needs_review"],
    }
    if result.get("review_reason"):
        info["review_reason"] = result["review_reason"]
    return info


def _ocr_text(result: dict) -> str:
    text = result["text"]
    if text and result["needs_review"]:
        return f"{text}\n\n> OCR transcription: needs human review against the original image."
    return text


def _authenticated_pdf_request(url: str, response) -> bool:
    """Check whether Store can refetch the original PDF without request credentials."""
    parsed = urlparse(url)
    if parsed.username is not None or parsed.password is not None:
        return True
    auth_params = {"access_token", "api_key", "key", "sig", "signature", "token"}
    if any(key.lower() in auth_params or key.lower().startswith(("x-amz-", "x-goog-"))
           for key, _ in parse_qsl(parsed.query)):
        return True
    for hop in (*getattr(response, "history", ()), response):
        headers = getattr(getattr(hop, "request_info", None), "headers", {})
        if "Authorization" in headers or "Cookie" in headers:
            return True
    return False


async def _register_scanned_pdf(
    pdf_bytes: bytes, ocr: OCR, *, title: str, path: Path | None, url: str | None,
    stage: bool, sensitivity: str,
) -> dict:
    locator = path.as_uri() if path is not None else safe_url_ref(url) if stage else url
    args = {
        "title": title or (path.stem if path is not None else Path(urlparse(url).path).stem) or "Scanned PDF",
        "project": "research", "owner": "researcher", "kind": "pdf", "sensitivity": sensitivity,
        "source_locator": locator,
    }
    if url is not None:
        args["source"] = {"url": locator}
    if path is not None:
        blob = await ocr.store.call("blob_put", {**args, "path": str(path)})
    elif not stage:
        blob = await ocr.store.call("blob_put", {**args, "url": url})
    else:
        await asyncio.to_thread(ocr.staging_dir.mkdir, mode=0o750, parents=True, exist_ok=True)
        # Create with restrictive permissions before writing; only give the shared
        # Store group read access once the PDF is complete.
        with tempfile.NamedTemporaryFile(dir=ocr.staging_dir, suffix=".pdf") as temp:
            def write_pdf() -> None:
                temp.write(pdf_bytes)
                temp.flush()
                os.fchmod(temp.fileno(), 0o640)

            await asyncio.to_thread(write_pdf)
            blob = await ocr.store.call("blob_put", {**args, "path": temp.name})
    expected = await asyncio.to_thread(lambda: hashlib.sha256(pdf_bytes).hexdigest())
    if blob["sha256"] != expected:
        raise OCRError("Store registered a PDF with a different SHA-256 than the fetched bytes")
    return blob


async def _pdf_to_text(
    pdf_bytes: bytes, ocr: OCR | None, *, path: Path | None = None, url: str | None = None,
    stage: bool = False, sensitivity: str = "private",
) -> tuple[str, str, dict]:
    """Keep native text; register image-only PDFs before transcribing their pages."""
    threshold = ocr.text_threshold if ocr is not None else DEFAULT_TEXT_THRESHOLD
    title, pages, sparse = await asyncio.to_thread(_pdf_text_layers, pdf_bytes, threshold)
    provenance, metadata = [], {}
    limit = min(len(sparse), ocr.max_pages) if ocr is not None else 0
    if ocr is not None and ocr.store is not None and sparse and len(sparse) == len(pages):
        blob = await _register_scanned_pdf(
            pdf_bytes, ocr, title=title, path=path, url=url, stage=stage, sensitivity=sensitivity,
        )
        result = await ocr.ocr_registered_pdf(blob_id=blob["blob_id"], document_id=blob["document_id"])
        metadata = {"blob_id": blob["blob_id"], "document_id": result["document_id"],
                    "version_id": result["version_id"]}
        for row in result["pages"]:
            if row["text"]:
                i = row["page_no"]
                pages[i - 1] = _ocr_text(row)
                provenance.append(_ocr_provenance(i, row))
    elif ocr is not None:
        for i in sparse[:limit]:
            try:
                result = await ocr.ocr_pdf_bytes(pdf_bytes, i)
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("OCR failed for PDF page %d (%s); keeping text layer", i, type(exc).__name__)
                continue
            if result["text"]:
                pages[i - 1] = _ocr_text(result)
                provenance.append(_ocr_provenance(i, result))
    if len(sparse) > limit:
        logger.warning(
            "Keeping text layer on %d sparse PDF page(s): %s",
            len(sparse) - limit, "OCR disabled or not allowed" if ocr is None else "OCR page limit reached",
        )

    body = await asyncio.to_thread(_join_pdf_pages, pages)

    # If no metadata title, try first line
    if not title and body:
        first_line = body.split("\n")[0].strip()
        if len(first_line) < 200:
            title = first_line

    if provenance:
        metadata["ocr_pages"] = provenance
    return title, body, metadata


def _markdown_to_text(md: str) -> tuple[str, str]:
    """Extract title and return markdown as-is (it's already readable text)."""
    title = ""
    for line in md.split("\n"):
        line = line.strip()
        if line.startswith("# "):
            title = line[2:].strip()
            break

    return title, md


def _extract_arxiv_metadata(html: str, arxiv_id: str) -> dict:
    """Extract metadata from arxiv HTML page."""
    soup = BeautifulSoup(html, "html.parser")
    meta = {"arxiv_id": arxiv_id, "source": "arxiv"}

    authors = []
    for tag in soup.find_all("meta", attrs={"name": "citation_author"}):
        if tag.get("content"):
            authors.append(tag["content"])
    if authors:
        meta["authors"] = authors

    date_tag = soup.find("meta", attrs={"name": "citation_date"})
    if date_tag and date_tag.get("content"):
        meta["date"] = date_tag["content"]

    return meta


# ---------------------------------------------------------------------------
# Convert raw response to text based on format
# ---------------------------------------------------------------------------

def _convert(text: str, fmt: ContentFormat) -> tuple[str, str]:
    """Convert a textual body to (title, text) based on detected format."""
    if fmt == ContentFormat.HTML:
        return _html_to_text(text)
    elif fmt == ContentFormat.MARKDOWN:
        return _markdown_to_text(text)
    else:
        # Plain text
        title = ""
        first_line = text.split("\n")[0].strip() if text else ""
        if len(first_line) < 200:
            title = first_line
        return title, text


# ---------------------------------------------------------------------------
# Public fetch functions
# ---------------------------------------------------------------------------

async def _fetch_url_direct(
    url: str,
    timeout: int = 60,
    *,
    ocr: OCR | None = None,
    sensitivity: str = "private",
    _shortlink_depth: int = 0,
    _no_brotli: bool = False,
) -> FetchResult:
    """Single-attempt fetch: HTTP GET, format detect, shortlink resolve, convert.

    Handles HTML, PDF, Markdown, and plain text automatically. Raises
    :class:`FetchBlockedError` on 403/429/503 (and on any 4xx/5xx from
    known-blocked hosts) so the :func:`fetch_url` orchestrator can try the
    readability-proxy fallback rather than retrying the same request.

    ``_no_brotli`` (internal) drops ``br`` from ``Accept-Encoding`` for a single
    retry when a server hands back an undecodable brotli body — see the
    ``ClientResponseError`` handler below.
    """
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    known_blocked = _is_known_blocked_host(host)
    headers = {**_HEADERS, "Accept-Encoding": "gzip, deflate"} if _no_brotli else _HEADERS
    try:
        async with aiohttp.ClientSession(headers=headers) as session:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
                if resp.status in (403, 429, 503) or (known_blocked and resp.status >= 400):
                    if known_blocked:
                        detail = (
                            f"{host} is on the known-anti-bot list; "
                            "fingerprint headers don't bypass it."
                        )
                    else:
                        detail = (
                            f"{resp.status} may be a bot challenge / rate-limit "
                            "rather than a real ACL deny; try the readability "
                            "fallback before assuming an authorization issue."
                        )
                    # Don't echo the full url — it may carry userinfo or
                    # sensitive query params that would leak via logs. Show
                    # scheme://host/path only.
                    safe_ref = f"{parsed.scheme}://{host}{parsed.path or ''}"
                    raise FetchBlockedError(
                        f"{safe_ref} returned {resp.status} despite browser "
                        f"headers. {detail} Fall back to WebFetch (or a "
                        "browser-driven fetcher) and pipe the result via "
                        "ingest_file.",
                        # Only carry the url when it has no embedded credentials —
                        # a consumer that logs/serializes exc.url must not leak
                        # user:pass@ basic-auth.
                        url=url if not (parsed.username or parsed.password) else None,
                    )
                resp.raise_for_status()
                content_type = resp.headers.get("Content-Type", "")
                # Where redirects ended (doi.org -> publisher): page-relative
                # links such as citation_pdf_url resolve against this.
                final_url = str(getattr(resp, "url", "") or url)
                fmt = _detect_format(url, content_type)

                if fmt == ContentFormat.PDF:
                    raw = await resp.read()
                    stage = ocr is not None and ocr.store is not None and _authenticated_pdf_request(url, resp)
                    text_content = ""
                else:
                    raw = b""
                    text_content = await resp.text()
    except aiohttp.ClientResponseError as exc:
        # aiohttp raises a synthetic 400 ClientResponseError when it can't decode
        # the response body's content-encoding — brotli sent but the `Brotli`
        # wheel isn't importable, or `br` returned despite our Accept-Encoding (a
        # misbehaving CDN). Match the SPECIFIC decode-failure shape (status 400 +
        # "Can not decode content-encoding" + brotli), not just any message
        # mentioning "content-encoding": a real server 400 or a different
        # undecodable encoding (zstd) must NOT trigger a pointless retry — only
        # dropping `br` can help, and only for the brotli case. Guard on
        # _no_brotli so we don't loop. (bug_khonliang-researcher_e5ad3234)
        _msg = (exc.message or "").lower()
        if (
            not _no_brotli
            and getattr(exc, "status", None) == 400
            and "can not decode content-encoding" in _msg
            and "brotli" in _msg
        ):
            logger.warning(
                "Undecodable content-encoding for %s; retrying without brotli",
                safe_url_ref(url),
            )
            return await _fetch_url_direct(
                url,
                timeout=timeout,
                ocr=ocr,
                sensitivity=sensitivity,
                _shortlink_depth=_shortlink_depth,
                _no_brotli=True,
            )
        raise

    if fmt == ContentFormat.HTML and _shortlink_depth < _MAX_SHORTLINK_REDIRECTS:
        target_url = _extract_linkedin_external_url(text_content, source_url=url)
        if target_url and target_url != url:
            logger.info("Resolved LinkedIn shortlink %s -> %s", url, target_url)
            result = await _fetch_url_direct(
                target_url,
                timeout=timeout,
                ocr=ocr,
                sensitivity=sensitivity,
                _shortlink_depth=_shortlink_depth + 1,
            )
            _record_shortlink_resolution(result.metadata, url)
            return result

    if fmt == ContentFormat.PDF:
        title, content, provenance = await _pdf_to_text(raw, ocr, url=url, stage=stage, sensitivity=sensitivity)
    else:
        title, content = _convert(text_content, fmt)
        provenance = {}

    reason = _no_content_reason(content)
    if reason:
        safe_ref = f"{parsed.scheme}://{host}{parsed.path or ''}"
        raise FetchNoContentError(
            f"{safe_ref} returned {reason}, not paper text. Try an arXiv or "
            "open-access copy, or fetch the page in a browser and pass the "
            "body to ingest_url_with_body.",
            url=url if not (parsed.username or parsed.password) else None,
            page_html=text_content if fmt == ContentFormat.HTML else "",
        )

    metadata = {"source": "web", "content_type": content_type, **provenance}
    if fmt == ContentFormat.HTML:
        metadata.update(_declared_paper_metadata(text_content, final_url, url))
    return FetchResult(
        url=url,
        title=title,
        content=content,
        format=fmt,
        metadata=metadata,
    )


def _readability_proxy_url(cfg, url: str) -> "str | None":
    """Build the readability-proxy URL for ``url`` from the fetcher config, or
    ``None`` if the fallback is disabled or ``url``'s host isn't allowlisted.

    ``cfg`` is the ``fetcher.readability_fallback`` config block::

        {"proxy": "https://r.jina.ai/{url}", "hosts": ["substack.com", ...]}

    Fail-closed: a missing/non-string ``proxy`` (or one without the ``{url}``
    placeholder) returns ``None`` — no external call unless explicitly
    configured. An empty/absent ``hosts`` list means "any host that got
    blocked"; a non-empty list restricts the fallback to those hosts (suffix
    match), so arbitrary URLs aren't silently shipped to an external proxy.
    """
    if not isinstance(cfg, dict):
        return None
    proxy = cfg.get("proxy")
    if not isinstance(proxy, str) or "{url}" not in proxy:
        return None
    parsed = urlparse(url)
    # Never hand a URL with embedded credentials (user:pass@host) to a
    # third-party proxy — fail closed rather than leak basic-auth.
    if parsed.username or parsed.password:
        return None
    # Normalize the optional host allowlist defensively: malformed YAML might
    # give a bare string, non-strings, uppercase, or leading-dot entries.
    raw_hosts = cfg.get("hosts")
    if isinstance(raw_hosts, str):
        raw_hosts = [raw_hosts]
    hosts = [
        h.lower().lstrip(".")
        for h in (raw_hosts or [])
        if isinstance(h, str) and h.strip()
    ]
    if hosts:
        host = (parsed.hostname or "").lower()
        if not any(host == h or host.endswith("." + h) for h in hosts):
            return None
    candidate = proxy.replace("{url}", url)
    # Fail closed if the expanded template isn't an absolute http(s) URL (e.g. a
    # scheme-less "r.jina.ai/{url}"): a malformed proxy must cleanly disable the
    # fallback, not trigger a broken proxy fetch that fails with a secondary
    # error.
    parsed_proxy = urlparse(candidate)
    if parsed_proxy.scheme not in ("http", "https") or not parsed_proxy.hostname:
        return None
    return candidate


async def fetch_url(
    url: str,
    timeout: int = 60,
    *,
    readability_fallback=None,
    ocr: OCR | None = None,
    sensitivity: str = "private",
) -> FetchResult:
    """Fetch any URL, auto-detect format, return clean text.

    On a blocked direct fetch (403/429/503, any 4xx/5xx from a known anti-bot
    host, or a 200 with no paper text: empty body or a bot-challenge /
    JavaScript-required page) this retries through a configured readability proxy when
    ``readability_fallback`` is set and the host is allowlisted; otherwise the
    original :class:`FetchBlockedError` propagates. Fail-closed: no proxy call
    happens unless the fallback is explicitly configured (see
    :func:`_readability_proxy_url`).
    """
    try:
        return await _fetch_url_direct(url, timeout, ocr=ocr, sensitivity=sensitivity)
    except FetchBlockedError as blocked:
        # Key the fallback on the URL that was actually blocked: for a resolved
        # shortlink the block happens on the final target (recursively inside
        # _fetch_url_direct), not the original shortlink, so the allowlist check
        # and proxy must use the target host.
        blocked_url = getattr(blocked, "url", None) or url
        proxy_url = _readability_proxy_url(readability_fallback, blocked_url)
        if proxy_url is None:
            raise  # fallback disabled, host not allowlisted, or url has creds
        # Sanitized references only — never log/persist the full url or the
        # proxy URL (which embeds the original url + any query params/tokens).
        parsed = urlparse(blocked_url)
        safe_ref = f"{parsed.scheme}://{(parsed.hostname or '').lower()}{parsed.path or ''}"
        proxy_host = urlparse(proxy_url).hostname or ""
        logger.info("Direct fetch blocked; retrying %s via readability proxy %s", safe_ref, proxy_host)
        try:
            result = await _fetch_url_direct(proxy_url, timeout, ocr=ocr, sensitivity=sensitivity)
        except asyncio.CancelledError:
            # Never turn cooperative cancellation into a FetchBlockedError —
            # let it propagate so shutdown/cancel paths finalise cleanly.
            raise
        except Exception as proxy_err:
            # Log only the exception TYPE — its str can embed the proxied URL
            # (original url + query params/tokens). Keep the raised message
            # sanitized too so nothing leaks via user surfaces.
            logger.warning(
                "readability proxy %s failed for %s: %s",
                proxy_host, safe_ref, type(proxy_err).__name__,
            )
            # ``from None`` so the chained proxy_err (whose str can embed the
            # proxied URL + tokens) can't be re-emitted via an upstream
            # ``logger.exception(...)`` traceback; the cause is already logged
            # above (type only). Carry the blocked url so callers can still tell
            # which URL failed.
            raise FetchBlockedError(
                f"{safe_ref} was blocked and the readability-proxy fallback "
                f"({proxy_host}) also failed.",
                url=blocked_url,
                page_html=blocked.page_html,
            ) from None
        # Stamp the result to the actually-blocked url (the resolved target for
        # a shortlink) so dedupe/backlinks key on the real resource, not the
        # proxy URL. Store only the proxy host, not the full templated URL.
        result.url = blocked_url
        result.metadata = {
            **result.metadata,
            "fetched_via": "readability_fallback",
            "readability_proxy": proxy_host,
        }
        return result


async def fetch_arxiv(
    arxiv_id_or_url: str, *, ocr: OCR | None = None, sensitivity: str = "private",
) -> FetchResult:
    """Fetch an arxiv paper by ID or URL.

    Tries formats in order: HTML → PDF → abstract page.
    """
    arxiv_id = extract_arxiv_id(arxiv_id_or_url)
    if not arxiv_id:
        raise ValueError(f"Cannot extract arxiv ID from: {arxiv_id_or_url}")

    async with aiohttp.ClientSession(headers=_HEADERS) as session:
        # Try HTML first
        html_url = f"https://arxiv.org/html/{arxiv_id}"
        async with session.get(html_url, timeout=aiohttp.ClientTimeout(total=60)) as resp:
            if resp.status == 200:
                html = await resp.text()
                title, content = _html_to_text(html)
                metadata = _extract_arxiv_metadata(html, arxiv_id)
                metadata["format_used"] = "html"
                return FetchResult(
                    url=html_url, title=title, content=content,
                    format=ContentFormat.HTML, metadata=metadata,
                )

        # Fall back to PDF
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
        logger.info("No HTML for %s, trying PDF", arxiv_id)
        pdf_bytes = None
        async with session.get(pdf_url, timeout=aiohttp.ClientTimeout(total=120)) as resp:
            if resp.status == 200 and "pdf" in resp.headers.get("Content-Type", "").lower():
                pdf_bytes = await resp.read()
                stage = ocr is not None and ocr.store is not None and _authenticated_pdf_request(pdf_url, resp)
        if pdf_bytes is not None:
            title, content, provenance = await _pdf_to_text(
                pdf_bytes, ocr, url=pdf_url, stage=stage, sensitivity=sensitivity,
            )
            return FetchResult(
                url=pdf_url, title=title, content=content, format=ContentFormat.PDF,
                metadata={"arxiv_id": arxiv_id, "source": "arxiv", "format_used": "pdf", **provenance},
            )

        # Last resort: abstract page
        abs_url = f"https://arxiv.org/abs/{arxiv_id}"
        logger.info("No PDF for %s, falling back to abstract", arxiv_id)
        async with session.get(abs_url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
            resp.raise_for_status()
            html = await resp.text()
            title, content = _html_to_text(html)
            metadata = _extract_arxiv_metadata(html, arxiv_id)
            metadata["format_used"] = "abstract"
            return FetchResult(
                url=abs_url, title=title, content=content,
                format=ContentFormat.HTML, metadata=metadata,
            )


async def fetch_raw(url: str, timeout: int = 30) -> str:
    """Fetch raw text content from a URL (for markdown files, READMEs, etc.)."""
    async with aiohttp.ClientSession(headers=_HEADERS) as session:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=timeout)) as resp:
            resp.raise_for_status()
            return await resp.text()


def _read_local_pdf(path: Path, ocr: OCR | None) -> tuple[bytes, OCR | None]:
    if ocr is not None:
        try:
            path = ocr.resolve_input(path)
        except PermissionError:
            # The legacy native-text path is still available; don't send an
            # out-of-root local file (including an escaping symlink) to OCR.
            ocr = None
    return path.read_bytes(), ocr


def _resolve_existing_file(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return resolved


def _read_local_text(path: Path, fmt: ContentFormat) -> tuple[str, str]:
    return _convert(path.read_text(errors="replace"), fmt)


async def fetch_file(path: str, *, ocr: OCR | None = None, sensitivity: str = "private") -> FetchResult:
    """Read a local file (PDF, image, Markdown, text, HTML) off the event loop."""
    p = Path(path)
    resolved = await asyncio.to_thread(_resolve_existing_file, p)
    metadata = {"source": "file", "path": str(resolved)}
    fmt = _detect_format(path, "")
    title = ""
    if fmt == ContentFormat.PDF:
        pdf_bytes, ocr = await asyncio.to_thread(_read_local_pdf, p, ocr)
        title, content, provenance = await _pdf_to_text(pdf_bytes, ocr, path=resolved, sensitivity=sensitivity)
        metadata.update(provenance)
    elif p.suffix.lower() in IMAGE_SUFFIXES:
        fmt, content = ContentFormat.IMAGE, ""
        if ocr is None:
            logger.warning("OCR disabled; no text extracted from local image")
        else:
            try:
                result = await ocr.ocr_page(path=p)
            except (RuntimeError, ValueError) as exc:
                logger.warning("OCR failed for local image (%s); no text extracted", type(exc).__name__)
            else:
                content = _ocr_text(result)
                if content:
                    metadata["ocr_pages"] = [_ocr_provenance(1, result)]
    else:
        title, content = await asyncio.to_thread(_read_local_text, resolved, fmt)

    return FetchResult(
        url=f"file://{resolved}", title=title or p.stem, content=content,
        format=fmt, metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Arxiv search (kept for backward compat)
# ---------------------------------------------------------------------------

async def search_arxiv(
    query: str, max_results: int = 20, sort_by: str = "relevance"
) -> list[SearchResult]:
    """Search arxiv for papers matching keywords."""
    import urllib.parse
    import xml.etree.ElementTree as ET

    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": sort_by,
        "sortOrder": "descending",
    }
    api_url = f"https://export.arxiv.org/api/query?{urllib.parse.urlencode(params)}"

    async with aiohttp.ClientSession(headers=_HEADERS) as session:
        async with session.get(api_url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
            resp.raise_for_status()
            xml_text = await resp.text()

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(xml_text)
    results = []

    for entry in root.findall("atom:entry", ns):
        title_el = entry.find("atom:title", ns)
        summary_el = entry.find("atom:summary", ns)
        id_el = entry.find("atom:id", ns)

        title = title_el.text.strip().replace("\n", " ") if title_el is not None else ""
        abstract = summary_el.text.strip().replace("\n", " ") if summary_el is not None else ""
        entry_url = id_el.text.strip() if id_el is not None else ""

        authors = []
        for author_el in entry.findall("atom:author", ns):
            name_el = author_el.find("atom:name", ns)
            if name_el is not None:
                authors.append(name_el.text.strip())

        arxiv_id = extract_arxiv_id(entry_url) or ""

        results.append(SearchResult(
            arxiv_id=arxiv_id,
            title=title,
            authors=authors,
            abstract=abstract,
            url=f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else entry_url,
        ))

    return results
