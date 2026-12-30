"""Search engines for finding research papers.

Each engine extends khonliang's BaseEngine with its own rate limits
and concurrency. They're composed via the search() function which
runs all enabled engines in parallel and merges results.

Engines:
  - ArxivEngine: arxiv API (Atom feed)
  - SemanticScholarEngine: Semantic Scholar API (free, no key needed)
  - GoogleScholarEngine: Google Scholar via SerpAPI (needs key) — TODO

Adding a new engine:
  1. Subclass BaseEngine
  2. Implement execute() returning List[EngineResult]
  3. Register in ENGINES dict below
"""

import asyncio
import dataclasses
import itertools
import logging
import re
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any, Awaitable, Callable, Dict, List, Optional

import aiohttp
from khonliang.research.engine import BaseEngine, EngineResult
from khonliang_researcher.relevance import cosine_similarity

from researcher.search_query import (
    arxiv_search_query,
    lexical_relevance,
    query_terms,
    term_patterns,
)

logger = logging.getLogger(__name__)

# Embeds a batch of texts; returns one vector per text, or [] when the
# embedder is unavailable (RelevanceScorer.embed's contract).
Embedder = Callable[[List[str]], Awaitable[List[List[float]]]]

# arXiv id without version: "2305.05176v2" and "2305.05176" are one paper.
_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(?:v\d+)?")

# Blend weights when embeddings are available. Lexical coverage keeps
# papers that literally contain the query's terms above ones that are only
# topically near it.
_SEMANTIC_WEIGHT = 0.6
_LEXICAL_WEIGHT = 0.4
_ABSTRACT_EMBED_CHARS = 1500

_HEADERS = {
    "User-Agent": "khonliang-researcher/0.1 (research tool; mailto:noreply@example.com)"
}


class ArxivEngine(BaseEngine):
    """Search arxiv via the Atom API."""

    name = "arxiv"
    max_threads = 2
    rate_limit = 3.0  # arxiv asks for 3s between requests
    timeout = 30.0

    async def execute(self, query: str, **kwargs: Any) -> List[EngineResult]:
        max_results = kwargs.get("max_results", 20)
        sort_by = kwargs.get("sort_by", "relevance")

        search_query = arxiv_search_query(query)
        if not search_query:
            return []
        params = {
            "search_query": search_query,
            "start": 0,
            "max_results": max_results,
            "sortBy": sort_by,
            "sortOrder": "descending",
        }
        api_url = f"https://export.arxiv.org/api/query?{urllib.parse.urlencode(params)}"

        async with aiohttp.ClientSession(headers=_HEADERS) as session:
            async with session.get(api_url) as resp:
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

            # Same canonical form Semantic Scholar results use, so the two
            # engines' copies of a paper dedupe in search_papers.
            id_match = _ARXIV_ID_RE.search(entry_url)
            arxiv_id = id_match.group(1) if id_match else ""
            results.append(EngineResult(
                title=title,
                content=abstract,
                url=f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else entry_url,
                source="arxiv",
                metadata={"authors": authors, "arxiv_id": arxiv_id},
            ))

        return results


class SemanticScholarEngine(BaseEngine):
    """Search Semantic Scholar (free API, no key needed)."""

    name = "semantic_scholar"
    max_threads = 2
    rate_limit = 1.0  # 100 req/5min for unauthenticated
    timeout = 15.0

    async def execute(self, query: str, **kwargs: Any) -> List[EngineResult]:
        max_results = min(kwargs.get("max_results", 20), 100)

        params = {
            "query": query,
            "limit": max_results,
            "fields": "title,abstract,url,authors,externalIds,year",
        }
        api_url = f"https://api.semanticscholar.org/graph/v1/paper/search?{urllib.parse.urlencode(params)}"

        async with aiohttp.ClientSession(headers=_HEADERS) as session:
            async with session.get(api_url) as resp:
                if resp.status == 429:
                    logger.warning("Semantic Scholar rate limited")
                    return []
                resp.raise_for_status()
                data = await resp.json()

        results = []
        for paper in data.get("data", []):
            title = paper.get("title", "")
            abstract = paper.get("abstract", "") or ""
            url = paper.get("url", "")

            # Prefer arxiv URL if available
            ext_ids = paper.get("externalIds", {}) or {}
            arxiv_id = ext_ids.get("ArXiv", "")
            if arxiv_id:
                url = f"https://arxiv.org/abs/{arxiv_id}"

            authors = [a.get("name", "") for a in (paper.get("authors") or [])]

            results.append(EngineResult(
                title=title,
                content=abstract,
                url=url,
                source="semantic_scholar",
                metadata={
                    "authors": authors,
                    "year": paper.get("year"),
                    "arxiv_id": arxiv_id,
                },
            ))

        return results


# TODO: Future engines to add
# - GoogleScholarEngine: via SerpAPI or scholarly lib (needs API key)
# - BlogEngine: RSS/Atom feeds from AI research blogs
#   Sources: Anthropic, OpenAI, Google DeepMind, Meta AI, Hugging Face,
#   Microsoft Research, Apple ML, Nvidia, Cohere, Mistral
# - DDGEngine: DuckDuckGo instant answers for broader web search
# - PapersWithCodeEngine: paperswithcode.com API for papers with implementations

# Import RSS engine
from researcher.rss import RSSEngine

# Registry of available engines
# RSS engine loads from feeds.opml if present
_opml = "feeds.opml" if __import__("pathlib").Path("feeds.opml").exists() else None
ENGINES: Dict[str, BaseEngine] = {
    "arxiv": ArxivEngine(),
    "semantic_scholar": SemanticScholarEngine(),
    "rss": RSSEngine(opml_path=_opml),
}


def _candidate_pool(max_results: int) -> int:
    """Per-engine fetch size: over-fetch so reranking has on-topic
    candidates to promote past each engine's own ordering. Over-fetching
    stops at 60 (arXiv slows sharply on large quorum pages), never below
    ``max_results``."""
    return min(max(3 * max_results, 25), max(60, max_results))


def _dedup_key(result: EngineResult) -> str:
    """arXiv versions and abs/pdf links of one paper share a key."""
    try:
        parsed = urllib.parse.urlparse(result.url)
        host = (parsed.hostname or "").lower()
    except ValueError:  # e.g. "https://[broken"
        host = ""
    if host == "arxiv.org" or host.endswith(".arxiv.org"):
        match = _ARXIV_ID_RE.search(parsed.path)
        if match:
            return f"arxiv:{match.group(1)}"
    return result.url.rstrip("/")


async def _semantic_scores(
    embed: Embedder, query: str, results: List[EngineResult]
) -> Optional[List[float]]:
    """Cosine of each result to the query, or None if embedding failed.

    The ``search_query:`` / ``search_document:`` prefixes are the retrieval
    task prompts of nomic-embed-text, the configured embedder.
    """
    texts = [f"search_query: {query}"] + [
        f"search_document: {r.title}. {r.content[:_ABSTRACT_EMBED_CHARS]}"
        for r in results
    ]
    vectors = await embed(texts)
    if len(vectors) != len(texts):
        return None
    query_vector = vectors[0]
    return [cosine_similarity(query_vector, v) for v in vectors[1:]]


async def search_papers(
    query: str,
    engines: Optional[List[str]] = None,
    max_results: int = 20,
    embed: Optional[Embedder] = None,
    trim: bool = True,
    **kwargs,
) -> List[EngineResult]:
    """Search engines in parallel, merge, dedupe, and rank by relevance.

    Each engine is over-fetched (``_candidate_pool``); the merged pool is
    scored against the query and the best ``max_results`` returned, each
    with ``score`` set. The score is query-term coverage, blended with
    embedding similarity when ``embed`` is given and succeeds.

    Args:
        query: Search keywords
        engines: List of engine names to use (default: all)
        max_results: Max results returned in total
        embed: Optional batch embedder (``RelevanceScorer.embed``)
        trim: False returns the whole ranked pool (sized for
            ``max_results``), for callers that fetch hits and walk past the
            ones whose fetch fails
        **kwargs: Passed to each engine
    """
    if max_results <= 0:
        return []
    engine_names = engines or list(ENGINES.keys())
    active_engines = [ENGINES[n] for n in engine_names if n in ENGINES]

    if not active_engines:
        return []

    # Start engines that need thread pools
    for e in active_engines:
        e.start()

    # Run all searches in parallel
    pool = _candidate_pool(max_results)
    tasks = [e.query(query, max_results=pool, **kwargs) for e in active_engines]
    all_results = await asyncio.gather(*tasks, return_exceptions=True)

    result_sets = []
    for result_set in all_results:
        if isinstance(result_set, Exception):
            logger.warning("Engine search failed: %s", result_set)
            continue
        result_sets.append(result_set)

    # Interleave engines rank by rank so ties keep each engine's own order
    # instead of favouring whichever engine was listed first. Of duplicate
    # copies, keep the one with the longer abstract (Semantic Scholar often
    # has none) at the first copy's rank.
    position: Dict[str, int] = {}
    merged: List[EngineResult] = []
    for rank_group in itertools.zip_longest(*result_sets):
        for r in rank_group:
            if r is None:
                continue
            key = _dedup_key(r)
            if key not in position:
                position[key] = len(merged)
                merged.append(r)
            elif len(r.content) > len(merged[position[key]].content):
                merged[position[key]] = r
    if not merged:
        return []

    patterns = term_patterns(query_terms(query))
    lexical = [lexical_relevance(patterns, r.title, r.content) for r in merged]
    semantic = await _semantic_scores(embed, query, merged) if embed else None
    # Scored copies: engines may hand out cached objects (RSSEngine does),
    # which one query's score must not overwrite for another caller.
    ranked = [
        dataclasses.replace(
            r,
            score=lexical[i] if semantic is None
            else _SEMANTIC_WEIGHT * semantic[i] + _LEXICAL_WEIGHT * lexical[i],
        )
        for i, r in enumerate(merged)
    ]
    ranked.sort(key=lambda r: -r.score)  # stable: ties keep interleaved order
    return ranked[:max_results] if trim else ranked
