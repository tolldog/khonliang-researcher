"""Per-site paper source adapters (fr_khonliang-researcher_2853db35, step 3).

An adapter recognises URLs from one site and knows how to get the paper text
and a stable canonical URL for them, where the generic fetch would get a
landing page, an abstract or a bot wall. ``ingest_paper`` asks
:func:`match_source` before falling back to the generic fetch.

Adding a site: subclass :class:`SourceAdapter`, implement ``match`` (cheap,
no network) and ``fetch``, append an instance to ``ADAPTERS``, and add a test
fixture. The adapter's ``name`` is what ``fetcher.adapters.disabled`` lists.

Sites whose landing pages declare ``citation_pdf_url`` (USENIX, ACL
Anthology, PMLR, most journal platforms) need no adapter: the generic fetch
follows that link when the landing page is only an abstract.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional
from urllib.parse import urlparse

from researcher.fetcher import FetchResult, extract_arxiv_id, fetch_arxiv, fetch_url
from researcher.ocr import OCR

logger = logging.getLogger(__name__)


@dataclass
class SourceMatch:
    """A URL an adapter claimed: the paper's canonical URL (the dedup key)
    and the adapter-specific target to fetch."""

    adapter: "SourceAdapter"
    canonical_url: str
    target: str


class SourceAdapter:
    name = ""

    def match(self, url: str) -> Optional[SourceMatch]:
        raise NotImplementedError

    async def fetch(
        self, match: SourceMatch, *, readability_fallback: Any = None, ocr: OCR | None = None,
    ) -> FetchResult:
        raise NotImplementedError


class ArxivSource(SourceAdapter):
    """arXiv IDs and URLs (abs, pdf, html): HTML, then PDF, then abstract."""

    name = "arxiv"

    def for_id(self, arxiv_id: str) -> SourceMatch:
        return SourceMatch(self, f"https://arxiv.org/abs/{arxiv_id}", arxiv_id)

    def match(self, url: str) -> Optional[SourceMatch]:
        # Hugging Face paper pages belong to their own adapter, so disabling
        # it actually stops the arXiv conversion.
        if _hf_path(url):
            return None
        arxiv_id = extract_arxiv_id(url)
        return self.for_id(arxiv_id) if arxiv_id else None

    async def fetch(
        self, match: SourceMatch, *, readability_fallback: Any = None, ocr: OCR | None = None,
    ) -> FetchResult:
        return await fetch_arxiv(match.target, **({"ocr": ocr} if ocr is not None else {}))


_HF_HOSTS = frozenset({"huggingface.co", "www.huggingface.co", "hf.co"})
_HF_REPO_RE = re.compile(
    r"^/(?:(datasets|spaces)/)?([\w.-]+)/([\w.-]+)"
    r"(?:/(?:blob|tree|resolve|raw)/([^/]+))?(?:/|$)"
)
# Top-level huggingface.co paths that are site pages, not "<owner>/<repo>".
_HF_RESERVED = frozenset({
    "docs", "blog", "learn", "models", "datasets", "spaces", "papers", "api",
    "organizations", "settings", "join", "login", "pricing", "tasks", "collections",
    "posts", "chat", "enterprise", "inference-endpoints", "new", "notifications",
    "terms-of-service", "privacy", "changelog", "storage", "hub", "about",
})


def _hf_path(url: str) -> Optional[str]:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or (parsed.hostname or "").lower() not in _HF_HOSTS:
        return None
    return parsed.path or "/"


class HuggingFacePaperSource(SourceAdapter):
    """huggingface.co/papers/<arXiv id> pages are arXiv papers with a
    discussion page on top; ingest the arXiv paper."""

    name = "huggingface_papers"

    def __init__(self, arxiv: ArxivSource):
        self._arxiv = arxiv

    def match(self, url: str) -> Optional[SourceMatch]:
        path = _hf_path(url)
        if not path or not path.startswith("/papers/"):
            return None
        arxiv_id = extract_arxiv_id(path.split("/")[2])
        if not arxiv_id:
            return None
        return SourceMatch(self, self._arxiv.for_id(arxiv_id).canonical_url, arxiv_id)

    async def fetch(
        self, match: SourceMatch, *, readability_fallback: Any = None, ocr: OCR | None = None,
    ) -> FetchResult:
        return await self._arxiv.fetch(match, ocr=ocr)


class HuggingFaceCardSource(SourceAdapter):
    """Model, dataset and Space cards: the repo's README.md as markdown,
    instead of the rendered page with its navigation and widgets."""

    name = "huggingface_cards"

    def match(self, url: str) -> Optional[SourceMatch]:
        path = _hf_path(url)
        m = _HF_REPO_RE.match(path or "")
        if not m:
            return None
        kind, owner, repo, rev = m.groups()
        if not kind and owner in _HF_RESERVED:
            return None
        prefix = f"/{kind}" if kind else ""
        repo_url = f"https://huggingface.co{prefix}/{owner}/{repo}"
        return SourceMatch(self, repo_url, f"{repo_url}/raw/{rev or 'main'}/README.md")

    async def fetch(
        self, match: SourceMatch, *, readability_fallback: Any = None, ocr: OCR | None = None,
    ) -> FetchResult:
        fetch_options = {"ocr": ocr} if ocr is not None else {}
        try:
            result = await fetch_url(match.target, readability_fallback=readability_fallback, **fetch_options)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - no README / gated / other branch
            logger.info(
                "No README at %s (%s); fetching the repo page", match.target, type(exc).__name__,
            )
            return await fetch_url(match.canonical_url, readability_fallback=readability_fallback, **fetch_options)
        result.url = match.canonical_url
        result.metadata = {**result.metadata, "source": "huggingface", "readme_url": match.target}
        if not result.title or result.title == "README":
            result.title = match.canonical_url.rsplit("huggingface.co/", 1)[-1]
        return result


ARXIV = ArxivSource()
ADAPTERS: tuple[SourceAdapter, ...] = (
    ARXIV,
    HuggingFacePaperSource(ARXIV),
    HuggingFaceCardSource(),
)


def disabled_adapters(cfg: Any) -> frozenset[str]:
    """Names listed under ``fetcher.adapters.disabled`` (malformed -> none)."""
    if not isinstance(cfg, dict):
        return frozenset()
    raw = cfg.get("disabled")
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, Iterable):
        return frozenset()
    return frozenset(str(n).strip().lower() for n in raw if isinstance(n, str) and n.strip())


def match_source(url: str, disabled: Iterable[str] = ()) -> Optional[SourceMatch]:
    """First enabled adapter that claims ``url``, or ``None``."""
    skip = set(disabled)
    for adapter in ADAPTERS:
        if adapter.name in skip:
            continue
        match = adapter.match(url)
        if match:
            return match
    return None
