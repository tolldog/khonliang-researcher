"""Resolve a paper's DOI to an open copy (arXiv or open-access PDF).

Publisher pages (IEEE, ACM, Springer, Elsevier, ...) are often paywalled,
JavaScript-rendered or behind a bot wall, so fetching them directly yields an
abstract, a challenge page or nothing. Most of those papers also exist in an
open, machine-readable form; OpenAlex and Semantic Scholar map a DOI to it.

``ingest_paper`` calls :func:`resolve_open_copy` before fetching a DOI-bearing
URL, and again when a direct fetch is blocked but the page exposed a DOI.
Lookups are best-effort: any API failure returns ``None`` and the caller falls
back to the direct fetch.
"""

from __future__ import annotations

import html as html_lib
import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import parse_qs, quote, unquote, urlparse

import aiohttp

from researcher.fetcher import extract_arxiv_id, iter_meta

logger = logging.getLogger(__name__)

_OPENALEX_WORK = "https://api.openalex.org/works/doi:{doi}"
_OPENALEX_WORKS = "https://api.openalex.org/works"
_S2_PAPER = "https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}"
_S2_TITLE_MATCH = "https://api.semanticscholar.org/graph/v1/paper/search/match"
_IEEE_API = "https://ieeexploreapi.ieee.org/api/v1/search/articles"
_IEEE_HOSTS = frozenset({"ieeexplore.ieee.org", "www.ieeexplore.ieee.org"})
_IEEE_DOC_PATH_RE = re.compile(r"^/(?:abstract/)?document/(\d+)(?:/|$)")
_IEEE_ARNUMBER_PATHS = frozenset({"/stamp/stamp.jsp", "/xpl/articleDetails.jsp", "/stampPDF/getPDF.jsp"})
# A title shorter than this is too generic ("Introduction", "Abstract") to
# identify a paper on its own.
_TITLE_KEY_MIN_WORDS = 4
_TITLE_KEY_MIN_CHARS = 20
_ARXIV_TITLE_PREFIX_RE = re.compile(r"^\s*\[\d{4}\.\d{4,5}(?:v\d+)?\]\s*")
_LOOKUP_TIMEOUT_S = 15

# DOI syntax: "10." + registrant code + "/" + suffix. The suffix may contain
# almost anything; stop at whitespace, quotes, angle brackets and the URL
# query/fragment delimiters.
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"'<>?#]+)")
_DOI_TRAILING = ".,;:]}"
_DOI_RESOLVER_HOSTS = frozenset({"doi.org", "dx.doi.org", "www.doi.org"})
# Files and sub-pages publishers append after the DOI in their URLs.
_DOI_URL_SUFFIX_RE = re.compile(
    r"/(?:abstract|full|fulltext|pdf|epdf|html|meta|references|figures|"
    r"citations|metrics|supplemental|suppl_file|reader)(?:/.*)?$",
    re.IGNORECASE,
)
_ARXIV_DOI_RE = re.compile(r"^10\.48550/arxiv\.(.+)$", re.IGNORECASE)
# bioRxiv/medRxiv (prefix 10.1101) URLs glue the version and file onto the
# DOI: .../10.1101/2020.01.01.123456v1.full.pdf -> 10.1101/2020.01.01.123456.
_RXIV_SUFFIX_RE = re.compile(
    r"(?:v\d+)?(?:\.(?:full|abstract|supplementary-material))?(?:\.pdf|\+html)?$",
    re.IGNORECASE,
)
# A DOI in a URL path must start a path segment, so a "10.x/" fragment in the
# middle of some other identifier doesn't trigger a lookup.
_PATH_DOI_START_RE = re.compile(r"(?:^|/)(10\.\d{4,9}/)")

_DOI_META_NAMES = frozenset({
    "citation_doi", "dc.identifier", "dcterms.identifier", "prism.doi",
    "bepress_citation_doi", "eprints.id_number",
})
_ARXIV_META_NAMES = frozenset({"citation_arxiv_id"})
_JSON_DOI_RE = re.compile(r'"doi"\s*:\s*"(10\.\d{4,9}/[^"]+)"', re.IGNORECASE)


@dataclass
class OpenCopy:
    """Where to fetch an open version of a paper.

    ``arxiv_id`` wins when present; otherwise ``url`` is an open-access PDF or
    landing page. ``source`` names the API that answered.
    """

    doi: str
    source: str
    arxiv_id: str = ""
    url: str = ""
    title: str = ""


def normalize_doi(raw: str) -> Optional[str]:
    """Return the DOI in ``raw`` (bare, ``doi:`` prefixed or inside a URL),
    lowercased with trailing punctuation and publisher sub-paths removed, or
    ``None`` when there is none.

    DOIs are case-insensitive, so the lowercase form is the dedup key.
    """
    if not raw:
        return None
    text = unquote(html_lib.unescape(raw.strip()))
    match = _DOI_RE.search(text)
    if not match:
        return None
    doi = match.group(1)
    doi = _DOI_URL_SUFFIX_RE.sub("", doi)
    # Trailing punctuation is not part of the DOI; a closing paren is only
    # when unbalanced (10.1016/S0140-6736(20)30183-5, 10.5555/x(1) keep theirs).
    while doi and (
        doi[-1] in _DOI_TRAILING
        or (doi[-1] == ")" and doi.count(")") > doi.count("("))
    ):
        doi = doi[:-1]
    if doi.startswith("10.1101/"):
        doi = _RXIV_SUFFIX_RE.sub("", doi)
    return doi.lower() if "/" in doi[3:] else None


def extract_doi(url_or_text: str) -> Optional[str]:
    """DOI carried by a URL or a bare ``doi:``/``10.x/...`` input.

    For URLs only the path (and a ``doi`` query parameter) is searched, so a
    DOI that merely appears in some unrelated query parameter is ignored.
    """
    if not url_or_text:
        return None
    candidate = url_or_text.strip()
    parsed = urlparse(candidate)
    if parsed.scheme in ("http", "https") and parsed.hostname:
        path = unquote(parsed.path or "")
        start = _PATH_DOI_START_RE.search(path)
        if start:
            return normalize_doi(path[start.start(1):])
        query_doi = re.search(r"(?:^|&)doi=([^&]+)", parsed.query or "")
        return normalize_doi(query_doi.group(1)) if query_doi else None
    if candidate.lower().startswith("doi:"):
        candidate = candidate[4:]
    return normalize_doi(candidate) if candidate.strip().startswith("10.") else None


def arxiv_id_from_doi(doi: str) -> Optional[str]:
    """arXiv's own DOIs (10.48550/arXiv.<id>) map straight to an arXiv ID."""
    match = _ARXIV_DOI_RE.match(doi or "")
    return extract_arxiv_id(match.group(1)) if match else None


def extract_page_identifiers(html: str, *, json_fallback: bool = True) -> tuple[Optional[str], Optional[str]]:
    """``(doi, arxiv_id)`` declared in a page's metadata.

    Reads Highwire/Dublin Core/PRISM ``<meta>`` tags first, then a ``"doi"``
    key in embedded JSON (many publisher SPAs ship their metadata that way).
    The JSON fallback is used only when the page names exactly one DOI: a page
    that also lists references or related articles would otherwise hand back
    a cited paper's DOI. Even one embedded DOI can be a cited paper's (a blog
    post about one paper), so ``json_fallback=False`` trusts meta tags only.
    """
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    for name, content in iter_meta(html):
        if not doi and name in _DOI_META_NAMES:
            doi = normalize_doi(content)
        elif not arxiv_id and name in _ARXIV_META_NAMES:
            arxiv_id = extract_arxiv_id(content)
    if not doi and json_fallback:
        found = {normalize_doi(m) for m in _JSON_DOI_RE.findall(html or "")}
        found.discard(None)
        if len(found) == 1:
            doi = found.pop()
    return doi, arxiv_id


def title_key(title: Any) -> Optional[str]:
    """Normalized form of a paper title for exact matching, or ``None`` when
    the title is too short to identify a paper.

    Case, accents, punctuation and BibTeX braces are dropped, so the USENIX
    ``{ServerlessLLM}: {Low-Latency} Serverless ...`` matches arXiv's
    ``ServerlessLLM: Low-Latency Serverless ...``.
    """
    if not isinstance(title, str):
        return None
    # arXiv's abstract page titles itself "[2401.14351] Title".
    title = _ARXIV_TITLE_PREFIX_RE.sub("", title)
    folded = unicodedata.normalize("NFKD", html_lib.unescape(title))
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch)).casefold()
    words = re.sub(r"[^\w]+|_", " ", folded).split()
    key = " ".join(words)
    if len(words) < _TITLE_KEY_MIN_WORDS or len(key) < _TITLE_KEY_MIN_CHARS:
        return None
    return key


def _open_access_cfg(cfg: Any) -> dict:
    return cfg if isinstance(cfg, dict) else {}


def _openalex_arxiv_id(work: dict) -> Optional[str]:
    arxiv_id = extract_arxiv_id((work.get("ids") or {}).get("arxiv") or "")
    if arxiv_id:
        return arxiv_id
    for loc in work.get("locations") or []:
        url = loc.get("landing_page_url") if isinstance(loc, dict) else None
        if _is_arxiv_url(url):
            arxiv_id = extract_arxiv_id(url)
            if arxiv_id:
                return arxiv_id
    return None


def _from_openalex(doi: str, work: dict) -> Optional[OpenCopy]:
    title = work.get("title") or work.get("display_name") or ""
    arxiv_id = _openalex_arxiv_id(work)
    locations = [loc for loc in (work.get("locations") or []) if isinstance(loc, dict)]
    if arxiv_id:
        return OpenCopy(doi=doi, source="openalex", arxiv_id=arxiv_id, title=title)
    best = work.get("best_oa_location")
    candidates = ([best] if isinstance(best, dict) else []) + [
        loc for loc in locations if loc.get("is_oa")
    ]
    for loc in candidates:
        url = loc.get("pdf_url") or loc.get("landing_page_url") or ""
        if url and not _is_resolver_link(url):
            return OpenCopy(doi=doi, source="openalex", url=url, title=title)
    return None


def _from_semantic_scholar(doi: str, paper: dict) -> Optional[OpenCopy]:
    title = paper.get("title") or ""
    arxiv_id = extract_arxiv_id((paper.get("externalIds") or {}).get("ArXiv") or "")
    if arxiv_id:
        return OpenCopy(doi=doi, source="semantic_scholar", arxiv_id=arxiv_id, title=title)
    pdf = (paper.get("openAccessPdf") or {}).get("url") or ""
    if pdf and not _is_resolver_link(pdf):
        return OpenCopy(doi=doi, source="semantic_scholar", url=pdf, title=title)
    return None


def _is_resolver_link(url: str) -> bool:
    """A doi.org link leads back to the publisher page, which is what we are
    trying to avoid; any other URL (even a publisher's own OA PDF) is a copy."""
    return (urlparse(url).hostname or "").lower() in _DOI_RESOLVER_HOSTS


def _is_arxiv_url(url: Any) -> bool:
    host = (urlparse(url).hostname or "").lower() if isinstance(url, str) else ""
    return host == "arxiv.org" or host.endswith(".arxiv.org")


async def _get_json(session: aiohttp.ClientSession, url: str, params: dict, headers: dict) -> Optional[dict]:
    async with session.get(
        url, params=params, headers=headers,
        timeout=aiohttp.ClientTimeout(total=_LOOKUP_TIMEOUT_S),
    ) as resp:
        if resp.status == 404:
            return None
        resp.raise_for_status()
        data = await resp.json(content_type=None)
        return data if isinstance(data, dict) else None


def ieee_article_number(url: str) -> Optional[str]:
    """IEEE Xplore's article number from a ``/document/N`` (or
    ``/abstract/document/N``, ``stamp.jsp?arnumber=N``) URL, else ``None``."""
    parsed = urlparse(url.strip()) if isinstance(url, str) else None
    if not parsed or (parsed.hostname or "").lower() not in _IEEE_HOSTS:
        return None
    match = _IEEE_DOC_PATH_RE.match(parsed.path)
    if match:
        return match.group(1)
    if parsed.path in _IEEE_ARNUMBER_PATHS:
        number = parse_qs(parsed.query).get("arnumber", [""])[0]
        return number if number.isdigit() else None
    return None


async def ieee_doi(article_number: str, cfg: Any = None) -> Optional[str]:
    """The DOI of IEEE Xplore article ``article_number``, from IEEE's Xplore
    Metadata API. ``cfg`` is the ``fetcher.ieee`` block; without an
    ``api_key`` there is no lookup. The ieeexplore.ieee.org pages themselves
    are behind bot detection, and no open index maps article numbers to DOIs.
    Best-effort: any failure returns ``None``.
    """
    options = cfg if isinstance(cfg, dict) else {}
    api_key = options.get("api_key")
    if not isinstance(api_key, str) or not api_key.strip() or not str(article_number).isdigit():
        return None
    params = {"article_number": str(article_number), "apikey": api_key.strip(), "format": "json"}
    try:
        async with aiohttp.ClientSession() as session:
            data = await _get_json(session, _IEEE_API, params, {})
    except Exception as exc:  # noqa: BLE001 - a lookup failure must not fail the ingest
        # Type only: the message can embed the request URL with the API key.
        logger.warning("IEEE Xplore API lookup failed for article %s: %s", article_number, type(exc).__name__)
        return None
    for article in (data or {}).get("articles") or []:
        if isinstance(article, dict) and str(article.get("article_number")) == str(article_number):
            doi = normalize_doi(article.get("doi") or "")
            if doi:
                logger.info("Resolved IEEE article %s to DOI %s", article_number, doi)
                return doi
    return None


@dataclass
class TitleMatch:
    """Identifiers of a work whose title exactly matches the queried one."""

    source: str
    doi: str = ""
    arxiv_id: str = ""


def _openalex_title_matches(key: str, data: dict) -> list[TitleMatch]:
    matches = []
    for work in data.get("results") or []:
        if not isinstance(work, dict) or title_key(work.get("title") or work.get("display_name")) != key:
            continue
        doi = normalize_doi((work.get("ids") or {}).get("doi") or work.get("doi") or "") or ""
        arxiv_id = _openalex_arxiv_id(work) or (arxiv_id_from_doi(doi) if doi else None) or ""
        if doi or arxiv_id:
            matches.append(TitleMatch(source="openalex", doi=doi, arxiv_id=arxiv_id))
    return matches


def _s2_title_matches(key: str, data: dict) -> list[TitleMatch]:
    papers = data.get("data") if isinstance(data.get("data"), list) else [data]
    matches = []
    for paper in papers:
        if not isinstance(paper, dict) or title_key(paper.get("title")) != key:
            continue
        ext = paper.get("externalIds") or {}
        doi = normalize_doi(ext.get("DOI") or "") or ""
        arxiv_id = extract_arxiv_id(ext.get("ArXiv") or "") or ""
        if doi or arxiv_id:
            matches.append(TitleMatch(source="semantic_scholar", doi=doi, arxiv_id=arxiv_id))
    return matches


async def lookup_by_title(title: str, cfg: Any = None) -> list[TitleMatch]:
    """DOIs and arXiv IDs of works titled exactly ``title`` (after
    :func:`title_key` normalization): OpenAlex first, Semantic Scholar if
    OpenAlex finds none or is unreachable.

    Used to recognise a paper fetched from a landing page with no DOI (USENIX)
    as one already stored under its arXiv copy. Best-effort like
    :func:`resolve_open_copy`: failures return an empty list.
    """
    key = title_key(title)
    if not key:
        return []
    options = _open_access_cfg(cfg)
    if options.get("enabled") is False:
        return []
    # OpenAlex filter values treat "," and "|" as operators; the normalized
    # words are enough for its title search.
    oa_params = {
        "filter": f"title.search:{key}",
        "select": "ids,doi,title,locations",
        "per-page": "10",
    }
    if isinstance(options.get("openalex_api_key"), str) and options["openalex_api_key"]:
        oa_params["api_key"] = options["openalex_api_key"]
    if isinstance(options.get("mailto"), str) and options["mailto"]:
        oa_params["mailto"] = options["mailto"]
    s2_headers = {}
    if isinstance(options.get("semantic_scholar_api_key"), str) and options["semantic_scholar_api_key"]:
        s2_headers["x-api-key"] = options["semantic_scholar_api_key"]
    lookups = [
        ("openalex", _OPENALEX_WORKS, oa_params, {}, _openalex_title_matches),
        ("semantic_scholar", _S2_TITLE_MATCH, {"query": key, "fields": "title,externalIds"},
         s2_headers, _s2_title_matches),
    ]
    async with aiohttp.ClientSession() as session:
        for name, url, params, headers, parse in lookups:
            try:
                data = await _get_json(session, url, params, headers)
            except Exception as exc:  # noqa: BLE001 - a lookup failure must not fail the ingest
                logger.warning("Title lookup via %s failed: %s", name, type(exc).__name__)
                continue
            matches = parse(key, data) if data else []
            if matches:
                return matches
    return []


async def resolve_open_copy(doi: str, cfg: Any = None) -> Optional[OpenCopy]:
    """Look up an open copy of ``doi``: OpenAlex first, Semantic Scholar if
    OpenAlex has none or is unreachable. Returns ``None`` when neither knows
    an open copy or both lookups fail.

    ``cfg`` is the ``fetcher.open_access`` config block; recognised keys:
    ``enabled`` (default true), ``openalex_api_key``, ``mailto`` (OpenAlex
    polite pool) and ``semantic_scholar_api_key``.
    """
    doi = normalize_doi(doi or "")
    if not doi:
        return None
    arxiv_id = arxiv_id_from_doi(doi)
    if arxiv_id:
        return OpenCopy(doi=doi, source="doi", arxiv_id=arxiv_id)
    options = _open_access_cfg(cfg)
    if options.get("enabled") is False:
        return None

    encoded = quote(doi, safe="/")
    lookups = []
    oa_params = {"select": "ids,title,best_oa_location,locations"}
    if isinstance(options.get("openalex_api_key"), str) and options["openalex_api_key"]:
        oa_params["api_key"] = options["openalex_api_key"]
    if isinstance(options.get("mailto"), str) and options["mailto"]:
        oa_params["mailto"] = options["mailto"]
    lookups.append(("openalex", _OPENALEX_WORK.format(doi=encoded), oa_params, {}, _from_openalex))
    s2_headers = {}
    if isinstance(options.get("semantic_scholar_api_key"), str) and options["semantic_scholar_api_key"]:
        s2_headers["x-api-key"] = options["semantic_scholar_api_key"]
    lookups.append((
        "semantic_scholar", _S2_PAPER.format(doi=encoded),
        {"fields": "title,externalIds,openAccessPdf"}, s2_headers, _from_semantic_scholar,
    ))

    async with aiohttp.ClientSession() as session:
        for name, url, params, headers, parse in lookups:
            try:
                data = await _get_json(session, url, params, headers)
            except Exception as exc:  # noqa: BLE001 - a lookup failure must not fail the ingest
                # Type only: the message can embed the request URL with the API key.
                logger.warning("Open-copy lookup via %s failed for %s: %s", name, doi, type(exc).__name__)
                continue
            copy = parse(doi, data) if data else None
            if copy:
                logger.info("Resolved DOI %s to open copy via %s", doi, name)
                return copy
    return None
