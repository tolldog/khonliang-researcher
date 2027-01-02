"""MCP server for khonliang-researcher.

Extends KhonliangMCPServer with custom research tools.
Standard knowledge_search, triple_query, etc. come free from khonliang.

Usage:
    python -m researcher.server
    python -m researcher.server --db data/researcher.db --config config.yaml
"""

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Literal, Optional

from khonliang.knowledge.store import Tier, EntryStatus
from khonliang.mcp import KhonliangMCPServer, compact_list, compact_entry, truncate, brief_or_full, format_response
from khonliang_bus.context import origin_is_trusted

from researcher.corpus_visibility import CorpusVisibility
from researcher.pipeline import create_pipeline, ResearchPipeline
from researcher.ocr import fetch_options

logger = logging.getLogger(__name__)


def _render_summary_markdown(summary: Any) -> str:
    """Render the summarizer's structured dict as markdown sections.

    The previous distill_paper output dropped the whole summary as
    ``json.dumps(..., indent=2)`` — visually a wall of escaped quotes
    and braces inside the surrounding markdown. Per CLAUDE.md's
    "every word must earn its place" rule, that JSON envelope is
    pure noise: keys/quotes/commas add tokens without adding signal.

    This renderer keeps every field the schema produces, but drops
    JSON syntax in favor of bullets and short headings. Unknown
    fields are surfaced verbatim under a generic "Other" section so
    schema additions don't silently disappear.

    Returns ``""`` when the input is not a non-empty dict, OR when
    no section emits content — i.e. when none of the known fields
    have renderable values AND there are no unknown-key extras to
    surface under "Other". (Summary containing only ``title`` is
    the canonical case: the surrounding handler already renders it
    as the top-level header.)
    """
    if not isinstance(summary, dict) or not summary:
        return ""

    # Build the rendered body without the "## Summary" header — we'll
    # only prepend the header if at least one section actually emits
    # content. Stops a bare "## Summary" from appearing when none of
    # the known fields have anything to render.
    body: list[str] = []

    # Authors render as an inline bold line for compact rendering.
    authors = summary.get("authors")
    if isinstance(authors, list):
        cleaned = [str(a).strip() for a in authors if str(a).strip()]
        if cleaned:
            body.append(f"**Authors:** {', '.join(cleaned)}")

    abstract = summary.get("abstract")
    if isinstance(abstract, str) and abstract.strip():
        body.append(f"**Abstract:** {abstract.strip()}")

    def _bullets(label: str, key: str) -> None:
        items = summary.get(key)
        if not isinstance(items, list):
            return
        # Drop blank/whitespace-only string items before deciding
        # whether to emit the section — otherwise a list of empty
        # strings would still produce "### Foo" with no bullets.
        cleaned: list[Any] = []
        for item in items:
            if isinstance(item, str):
                stripped = item.strip()
                if stripped:
                    cleaned.append(stripped)
            else:
                cleaned.append(item)
        if not cleaned:
            return
        body.append(f"\n### {label}")
        for item in cleaned:
            if isinstance(item, str):
                body.append(f"- {item}")
            else:
                body.append(f"- {item!r}")

    _bullets("Key findings", "key_findings")
    _bullets("Methods", "methods")
    _bullets("Results", "results")
    _bullets("Limitations", "limitations")

    # Domains + keywords are token lists; render inline.
    domains = summary.get("domains")
    if isinstance(domains, list):
        cleaned = [str(d).strip() for d in domains if str(d).strip()]
        if cleaned:
            body.append(f"\n**Domains:** {', '.join(cleaned)}")
    keywords = summary.get("keywords")
    if isinstance(keywords, list):
        cleaned = [str(k).strip() for k in keywords if str(k).strip()]
        if cleaned:
            # Match Domains' leading "\n" so Keywords doesn't butt up
            # against the previous line when Domains is absent.
            body.append(f"\n**Keywords:** {', '.join(cleaned)}")

    # Surface unknown fields so schema additions don't vanish silently.
    known = {
        "title", "authors", "abstract", "key_findings", "methods",
        "results", "limitations", "domains", "keywords",
    }
    extras = {k: v for k, v in summary.items() if k not in known}
    if extras:
        body.append("\n### Other")
        for k, v in extras.items():
            body.append(f"- **{k}:** {v}")

    if not body:
        return ""
    return "\n".join(["## Summary", *body])


def _compact_field(value: Any, limit: int = 80) -> str:
    """Sanitize a value for inclusion in pipe-delimited compact output.

    Replaces newlines and pipe characters that would otherwise corrupt
    downstream parsing, then truncates to ``limit`` chars.
    """
    if value is None:
        return "?"
    text = str(value).replace("\r", " ").replace("\n", " ").replace("|", "/")
    return truncate(text.strip(), limit)


def _filter_taxonomy(taxonomy: dict[str, Any], audience: str = "") -> tuple[list[dict], list[dict]]:
    groups = list(taxonomy.get("groups", []))
    relationships = list(taxonomy.get("relationships", []))
    audience = str(audience or "").strip()
    if not audience:
        return groups, relationships

    selected_codes = {g["code"] for g in groups if g.get("audience") == audience}
    parent_codes = {
        rel["target"]
        for rel in relationships
        if rel.get("source") in selected_codes and rel.get("predicate") == "specializes"
    }
    selected_codes |= parent_codes
    return (
        [g for g in groups if g.get("code") in selected_codes],
        [
            rel for rel in relationships
            if rel.get("source") in selected_codes and rel.get("target") in selected_codes
        ],
    )


def _parse_feed_metadata(metadata: str) -> tuple[Optional[dict], Optional[str]]:
    """Parse a caller-supplied JSON-object string for the feed-registry tools.

    Returns ``(parsed_dict, error_message)`` — exactly one is non-None. A
    plain ``{"error": ...}`` sentinel dict would misfire on a legitimate
    caller metadata payload that happens to have an "error" key (Copilot
    finding on PR #71), so the parse-failure signal is carried out-of-band
    instead.
    """
    try:
        parsed = json.loads(metadata)
    except (TypeError, ValueError) as e:
        return None, f"metadata must be valid JSON: {e}"
    if not isinstance(parsed, dict):
        return None, "metadata must be a JSON object"
    return parsed, None


def _format_concept_taxonomy_limited(
    taxonomy: dict[str, Any],
    *,
    audience: str = "",
    detail: str = "brief",
    limit: int = 50,
) -> str:
    groups, relationships = _filter_taxonomy(taxonomy, audience)
    audience = str(audience or "").strip()
    if not groups:
        suffix = f" for audience '{audience}'" if audience else ""
        return f"No taxonomy groups{suffix}. Distill some papers first."

    groups = sorted(groups, key=lambda g: (g.get("audience", ""), g.get("code", "")))
    relationships = sorted(relationships, key=lambda r: (r.get("source", ""), r.get("target", "")))
    total_groups = len(groups)
    max_groups = max(1, int(limit))
    shown_groups = groups[:max_groups]
    shown_group_codes = {g.get("code") for g in shown_groups}
    relationships = [
        rel
        for rel in relationships
        if rel.get("source") in shown_group_codes and rel.get("target") in shown_group_codes
    ]

    def compact():
        return "\n".join(
            f"{g['code']}|{_compact_field(g.get('audience'), 32)}|"
            f"{_compact_field(g.get('label'), 60)}|entities={len(g.get('entities', []))}"
            for g in shown_groups
        )

    def brief():
        lines = [
            f"Concept taxonomy: {total_groups} groups, showing {len(shown_groups)}, "
            f"{len(relationships)} relationships"
        ]
        for group in shown_groups:
            entities = ", ".join(group.get("entities", [])[:3])
            if len(group.get("entities", [])) > 3:
                entities += f", +{len(group['entities']) - 3} more"
            lines.append(
                f"{group['code']} [{group.get('audience', 'general')}] "
                f"{group.get('label', '?')} ({len(group.get('entities', []))})"
            )
            if entities:
                lines.append(f"  {entities}")
        return "\n".join(lines)

    def full():
        lines = [brief()]
        if relationships:
            lines.append("\nRelationships:")
            for rel in relationships[:80]:
                lines.append(f"  {rel['source']} -[{rel['predicate']}]-> {rel['target']}")
        return "\n".join(lines)

    return format_response(compact, brief, full, detail)


def create_research_server(pipeline: ResearchPipeline):
    """Create MCP server with khonliang base tools + custom research tools."""
    from researcher.synthesizer import Synthesizer
    from researcher.worker import DistillWorker

    visibility = CorpusVisibility(pipeline)
    base = KhonliangMCPServer(knowledge_store=visibility.knowledge, triple_store=visibility.triples)
    base.add_guide("research_guide", "how to discover, distill, and use research papers")
    mcp = base.create_app()

    _RESEARCH_GUIDE = """\
# Research Pipeline Guide

## Quick start
1. `find_papers(query)` — search arxiv + semantic scholar
2. `fetch_paper(url)` — ingest a paper into the knowledge store
3. `start_distillation()` — summarize + extract triples + score relevance
4. `synergize_concepts()` — find concept bundles for developer to turn into FRs

## Discovery
- `find_papers(query, engines="arxiv,semantic_scholar")` — search by keyword
- `browse_feeds(query, relevant_only=True)` — scan RSS feeds for new posts
- `research_capabilities(project)` — generate queries from scanned code capabilities
- `scan_codebase(project)` — AST-scan a project to discover what it already does
- `ingest_github(repo_url)` — cleanroom-extract concepts from a GitHub repo

## Ingestion
- `fetch_paper(url)` — single paper (arxiv, HTML, PDF)
- `fetch_papers_batch(urls)` — comma-separated URLs, concurrent fetch
- `fetch_paper_list(url)` — parse an awesome-list or bibliography page
- `ingest_file(path)` — local file (PDF, HTML, Markdown, text)
- `ingest_idea(text)` — decompose informal text into researchable claims

## Distillation
- `start_distillation(batch_size)` — process pending queue (0 = all)
- `distill_paper(entry_id)` — distill a single paper
- `worker_status()` — check queue depth and progress
- `reading_list(detail)` — see pending/distilled/failed/skipped counts

Papers below the relevance threshold are auto-skipped.
Each distilled paper produces: structured summary, relationship triples,
and per-project applicability scores.

## Exploration
- `knowledge_search(query)` — full-text search across all stored content
- `find_relevant(query, project)` — search filtered by project relevance
- `concept_tree(concept)` — trace a concept's connections as a tree
- `concept_path(start, end)` — find how two concepts connect
- `concept_matrix(min_connections)` — entity × document coverage matrix
- `concepts_for_project(project)` — concepts ranked by project relevance
- `paper_context(query)` — build rich context for prompt injection
- `triple_query(subject)` — query the relationship graph directly

## Synthesis
- `synthesize_topic(topic)` — cross-paper analysis of a theme
- `synthesize_project(project)` — applicability brief for a project
- `synthesize_landscape()` — map major directions, trends, gaps
- `project_landscape(project)` — per-project view with concepts and capabilities
- `brief_on(topic, in_context_of)` — single-shot topic-in-context brief
  (multi-query recall; reuses stored distills, no new LLM synth call)

## Feature Requests
Researcher no longer owns active FR lifecycle. Use developer for
`promote_fr`, `feature_requests`, `next_fr`, status updates, dependencies,
milestones, and work units. Researcher keeps historical FR records only so
paper/evidence references remain resolvable by ID.

- `synergize_concepts()` — concept bundles for developer to evaluate
- `project_capabilities(target)` — what exists vs what's planned

## Ideas Pipeline
- `ingest_idea(text)` — parse claims + generate search queries
- `research_idea(idea_id)` — find papers for each claim; links stored hits too
- `link_paper_to_idea(idea_id, papers)` — link stored papers (ids/URLs) by hand
- `brief_idea(idea_id)` — synthesize claim-by-claim assessment

## Evaluation
- `evaluate_capability(capability)` — assess if a khonliang feature helps researcher
- `score_relevance(entry_id)` — score a paper against all projects
- `health_check()` — verify Ollama, models, DB, disk

## detail parameter
Most tools accept detail="compact|brief|full":
- compact: key=value pairs for agent loops
- brief: structured one-line-per-item (default)
- full: rich detail with context"""

    @mcp.tool()
    async def research_guide() -> str:
        """how to discover, distill, and use research papers"""
        return _RESEARCH_GUIDE

    synthesizer = Synthesizer(visibility.knowledge, visibility.triples, pipeline.pool, pipeline.relevance)
    worker = DistillWorker(pipeline)
    write_pipeline = pipeline
    pipeline = visibility.pipeline

    # ------------------------------------------------------------------
    # Capability tracking helpers
    # ------------------------------------------------------------------

    def _update_capability_status(target: str, title: str, concept: str, status: str, fr_id: str = ""):
        """Track what exists/is planned per project. Auto-updated on FR status changes."""
        from researcher.pipeline import update_capability_status
        update_capability_status(pipeline.knowledge, target, title, concept, status, fr_id)

    # ------------------------------------------------------------------
    # Custom research tools
    # ------------------------------------------------------------------

    @mcp.tool()
    async def fetch_paper(url: str) -> str:
        """Fetch and store a research paper by URL or arxiv ID.

        Supports arxiv HTML pages, abstract pages, and generic URLs.
        Returns the entry ID for later distillation.
        """
        try:
            entry_id = await write_pipeline.ingest_paper(url)
            if entry_id:
                entry = pipeline.knowledge.get(entry_id)
                if entry is None:
                    return f"Entry ID: {entry_id}"
                title = entry.title
                size = len(entry.content or "")
                if size < 500:
                    return f"WARNING: {title}\nEntry ID: {entry_id}\nContent: {size} chars — likely abstract-only or fetch failed"
                return f"Ingested: {title}\nEntry ID: {entry_id}\nContent: {size:,} chars"
            return f"Failed to ingest: {url}"
        except Exception as e:
            return f"Error fetching {url}: {e}"

    @mcp.tool()
    async def ingest_file(path: str, sensitivity: Literal["private", "public"] = "private") -> str:
        """Ingest a local file (PDF, image, HTML, Markdown, or text).

        Reads the file, auto-detects format, extracts text, and stores it.
        Ingested files are private unless explicitly marked public.
        Returns the entry ID for later distillation.
        """
        if sensitivity == "public" and not origin_is_trusted():
            return "Only a trusted origin can ingest a file as public."
        from researcher.fetcher import fetch_file
        try:
            options = fetch_options(pipeline)
            if sensitivity != "private":
                options["sensitivity"] = sensitivity
            result = await fetch_file(path, **options)
            if not result.content.strip():
                return f"No text content extracted from: {path}"

            import hashlib
            from khonliang.knowledge.store import KnowledgeEntry, Tier, EntryStatus

            entry_id = hashlib.sha256(path.encode()).hexdigest()[:16]
            entry = KnowledgeEntry(
                id=entry_id,
                tier=Tier.IMPORTED,
                title=result.title or path,
                content=result.content,
                source=result.url,
                scope="research",
                tags=["paper", f"format:{result.format.value}"],
                status=EntryStatus.INGESTED,
                metadata={
                    "url": result.url,
                    "format": result.format.value,
                    "fetched_at": result.fetched_at,
                    **result.metadata,
                    "sensitivity": sensitivity,
                },
            )
            pipeline.knowledge.add(entry)
            pipeline.sync_passages(entry)
            if sensitivity == "private" and not origin_is_trusted():
                return f"Ingested file. Entry ID: {entry_id}\n1 private source withheld."
            return f"Ingested: {result.title} ({result.format.value})\nEntry ID: {entry_id}"
        except FileNotFoundError:
            return f"File not found: {path}"
        except Exception as e:
            return f"Error reading {path}: {e}"

    @mcp.tool()
    async def ingest_url_with_body(
        url: str, body: str, title: str = "",
        content_type: str = "text/markdown",
    ) -> str:
        """Ingest a URL whose page body was fetched OUTSIDE the service.

        The recovery path when fetch_paper is blocked (403/429/503, or a known
        anti-bot host) and the service
        can't retrieve the page itself: an agent with a working fetcher (browser
        WebFetch, Playwright, an external distiller) hands the already-retrieved
        body here. Stores an entry in the same shape as fetch_paper success;
        the stored entry's source is the URL (arxiv-canonicalized for dedupe).
        Returns the entry ID for later distillation.
        """
        # Validate types before any .strip() so a non-string arg returns a
        # clean error instead of crashing the tool with AttributeError.
        if not isinstance(url, str):
            return "Error: url must be a string"
        if not isinstance(body, str):
            return "Error: body must be a string"
        if not isinstance(title, str):
            return "Error: title must be a string"
        if not isinstance(content_type, str):
            return "Error: content_type must be a string"
        url = url.strip()
        if not url:
            return "Error: url is required"
        if not body.strip():
            return "Error: body is required"
        # Contract is "Ingest a URL" — reject non-http(s)/non-hostname inputs
        # (file://, bare strings) up-front so they can't land in the store as a
        # bogus source. The error names no specifics, so it can't leak the input.
        from researcher.fetcher import is_http_url, safe_url_ref

        if not is_http_url(url):
            return "Error: url must be an absolute http(s) URL"
        # All tool output echoes the URL — it may carry userinfo / query tokens,
        # so use a sanitized scheme://host/path ref everywhere (as fetcher does),
        # not just on the error path.
        safe_ref = safe_url_ref(url)
        try:
            entry_id = await pipeline.ingest_url_with_body(
                url, body, title=title.strip(),
                content_type=content_type.strip() or "text/markdown",
            )
        except Exception as e:
            # Log/return only the exception type — its str can embed the
            # URL/tokens, and even server-side logs shouldn't leak them.
            logger.warning("ingest_url_with_body failed for %s: %s", safe_ref, type(e).__name__)
            return f"Error ingesting {safe_ref}: {type(e).__name__}"
        if not entry_id:
            return f"No extractable content in body for: {safe_ref}"
        return f"Ingested URL (caller body): {safe_ref}\nEntry ID: {entry_id}"

    @mcp.tool()
    async def fetch_paper_list(url: str) -> str:
        """Parse a URL containing a list of papers (awesome-list, bibliography, etc.).

        Uses LLM to understand the list format and extract paper references.
        Returns the discovered papers with titles, URLs, and categories.
        """
        try:
            papers = await pipeline.ingest_paper_list(url)
            if not papers:
                return "No papers found in the list."

            lines = [f"Found {len(papers)} papers:\n"]
            current_cat = ""
            for p in papers:
                if p.category != current_cat:
                    current_cat = p.category
                    lines.append(f"\n## {current_cat}")
                lines.append(f"- {p.title or '(untitled)'}: {p.url}")

            lines.append(
                f"\nUse fetch_paper(url) to ingest individual papers, "
                f"or fetch_papers_batch(urls) to fetch multiple."
            )
            return "\n".join(lines)
        except Exception as e:
            return f"Error parsing list from {url}: {e}"

    @mcp.tool()
    async def fetch_papers_batch(urls: str) -> str:
        """Fetch multiple papers concurrently. Pass comma-separated URLs."""
        url_list = [u.strip() for u in urls.split(",") if u.strip()]
        if not url_list:
            return "No URLs provided."

        from researcher.parser import PaperReference
        from researcher.fetcher import FetchBlockedError, safe_url_ref

        refs = [PaperReference(title="", url=u) for u in url_list]
        failures: list = []
        entry_ids = await pipeline.ingest_papers_from_list(refs, failures=failures)
        lines = [
            f"Ingested {len(entry_ids)} of {len(url_list)} papers.",
            f"Entry IDs: {', '.join(entry_ids)}",
        ]
        if failures:
            lines.append("Failed:")
            for url, exc in failures:
                # FetchBlockedError messages are built from sanitized refs;
                # other exceptions may embed the raw URL, so show the type only.
                detail = str(exc) if isinstance(exc, FetchBlockedError) else type(exc).__name__
                try:
                    ref = safe_url_ref(url)
                except ValueError:  # malformed URL, e.g. "https://[broken"
                    ref = "<invalid url>"
                lines.append(f"- {ref}: {detail}")
        return "\n".join(lines)

    @mcp.tool()
    async def strike_paper(entry_id: str, confirm: bool = False, requested_by: str = "") -> str:
        """Delete a stored paper: the entry, its summary, its triple provenance,
        its catalog card and every URL alias, so the URL can be re-imported.

        Irreversible. Refuses while the paper is being distilled. Use for bad
        entries (empty fetches, wrong documents); ``digest`` history is kept.
        On success, the bus agent attempts to publish ``research.paper.struck``.

        Args:
            entry_id: The stored paper's entry ID.
            confirm: Set to true to authorize the irreversible deletion.
            requested_by: Optional self-reported requester for the digest and event.
        """
        if not confirm:
            return "Error: set confirm=true to permanently delete the paper"
        if not isinstance(entry_id, str) or not entry_id.strip():
            return "Error: entry_id is required"
        entry_id = entry_id.strip()
        entry = pipeline.knowledge.get(entry_id)
        if entry is None:
            return f"Entry {entry_id} not found"
        if entry.tier != Tier.IMPORTED:
            # Summaries/derived entries are removed with their paper; striking
            # one alone would leave the paper DISTILLED without a summary.
            return f"Entry {entry_id} is not a stored paper (tier {entry.tier.name}); strike its paper instead"
        # Hold the distill lock so a concurrent distill can't re-create the
        # summary/triples we are deleting.
        if not pipeline.locks.claim(entry_id):
            return f"Entry {entry_id} is being distilled; try again when it finishes"
        try:
            removed = write_pipeline.strike(entry_id, requested_by=requested_by)
        finally:
            pipeline.locks.release(entry_id)
        if "error" in removed:
            return removed["error"]

        topic = "research.paper.struck"
        event_status = f"{topic} not published (no bus publisher)"
        if pipeline.event_publisher is not None:
            try:
                await pipeline.event_publisher(topic, {
                    "entry_id": entry_id,
                    "title": removed["title"],
                    "url": removed["url"],
                    "requested_by": requested_by,
                    "at": time.time(),
                })
            except Exception:
                logger.warning("Could not publish %s for %s", topic, entry_id, exc_info=True)
                event_status = f"{topic} not published (publish failed)"
            else:
                event_status = f"{topic} published"
        return (
            f"Struck {entry_id} ({removed['title']}): paper removed, "
            f"summary {'removed' if removed['summary'] else 'none'}, "
            f"{removed['triples']} triple(s) removed; {event_status}"
        )

    @mcp.tool()
    async def distill_paper(entry_id: str) -> str:
        """Run LLM distillation on a stored paper.

        Produces: structured summary, relationship triples,
        and applicability assessments for configured projects.
        """
        result = await pipeline.distill(entry_id)
        if getattr(result, "skipped", False):
            return (f"Distillation already in progress for {entry_id} "
                    f"(held by another drainer): {result.title}")

        # `stuck` is orthogonal to success/errored (codex P2 round 8) — it can
        # be True alongside success=True (distillation worked but the final
        # lock release didn't) or alongside a plain content FAILED, not just
        # the `errored` path. Append it to whichever branch below returns, so
        # a leaked lock is never misreported as a clean/plain outcome.
        stuck_suffix = (
            f"\n\n**Warning:** the distill lock for {entry_id} could not be "
            f"released and is now stuck — it will be skipped on every future "
            f"drain attempt until this process restarts."
            if getattr(result, "stuck", False) else ""
        )

        if getattr(result, "errored", False):
            if getattr(result, "stuck", False):
                return (f"Distillation hit a transient DB error for {entry_id} "
                        f"and the distill lock itself is stuck — needs a "
                        f"process restart to recover, not just a retry.")
            return (f"Distillation hit a transient DB error for {entry_id} "
                    f"— left pending, retry shortly.")
        if not result.success:
            error = getattr(result, "error", None)
            detail = f" — {error}" if error else ""
            return f"Distillation failed for {entry_id}: {result.title}{detail}{stuck_suffix}"

        parts = [f"# {result.title}\n"]

        if result.summary:
            # The renderer can legally return "" (e.g. summary
            # contains only `title`, which the surrounding header
            # already covers, or all renderable fields are blank).
            # Skip the append in that case so we don't introduce
            # an empty element into `parts` and a stray blank line
            # into the final output.
            rendered_summary = _render_summary_markdown(result.summary)
            if rendered_summary:
                parts.append(rendered_summary)

        if result.triples:
            parts.append(f"\n## Relationships ({len(result.triples)} triples)")
            for t in result.triples:
                conf = t.get("confidence", 0)
                parts.append(
                    f"- {t.get('subject', '?')} "
                    f"—[{t.get('predicate', '?')}]→ "
                    f"{t.get('object', '?')} ({conf:.0%})"
                )

        if result.assessments:
            parts.append("\n## Applicability")
            for project, assessment in result.assessments.items():
                if isinstance(assessment, dict):
                    score = assessment.get("score", 0)
                    reasoning = assessment.get("reasoning", "")
                    parts.append(f"\n### {project} (score: {score:.0%})")
                    parts.append(reasoning)
                    ideas = assessment.get("implementation_ideas", [])
                    if ideas:
                        parts.append("Implementation ideas:")
                        for idea in ideas:
                            parts.append(f"  - {idea}")

        return "\n".join(parts) + stuck_suffix

    @mcp.tool()
    async def distill_pending() -> str:
        """Distill all papers that haven't been processed yet."""
        results = await pipeline.distill_all_pending()
        if not results:
            return "No pending papers to distill."

        succeeded = sum(1 for r in results if r.success)
        lines = [f"Distilled {succeeded}/{len(results)} papers:\n"]
        for r in results:
            if getattr(r, "skipped", False):
                status = "skip"  # held by another drainer, not a failure
            elif getattr(r, "errored", False):
                # A transient DB outage in the pre-LLM window, not a content
                # failure — reporting it as FAILED here (while distill_paper's
                # single-entry tool distinguishes it) would misrepresent an
                # infra hiccup as terminal in batch mode (codex P2 round 6,
                # bug 706df96b).
                status = "stuck" if getattr(r, "stuck", False) else "error"
            elif r.success:
                status = "ok"
            else:
                status = "FAILED"
            # `stuck` is orthogonal to success/errored (codex P2 round 8) —
            # it can co-occur with an "ok" or "FAILED" status (the lock leak
            # happens on the final release, independent of whether
            # distillation itself succeeded), not just the `errored`/"stuck"
            # status above. Mark it distinctly rather than silently
            # reporting a leaked lock as a clean "ok".
            if status not in ("skip", "stuck") and getattr(r, "stuck", False):
                status = f"{status}+stuck"
            lines.append(f"  [{status}] {r.title}")
        return "\n".join(lines)

    @mcp.tool()
    async def research_capabilities(
        project: str = "", num_queries: int = 5, max_results: int = 5,
    ) -> str:
        """Search for papers that could improve a project based on its scanned capabilities.

        Uses AST-scanned capabilities to generate targeted search queries,
        then searches arxiv/semantic scholar. Run scan_codebase first.
        """
        result = await pipeline.research_from_capabilities(
            project=project or None,
            num_queries=num_queries,
            max_results=max_results,
        )
        if "error" in result:
            return result["error"]

        lines = []
        for q in result.get("queries", []):
            lines.append(f"## [{q['project']}] {q['query']}")
            if q.get("rationale"):
                lines.append(f"  Why: {q['rationale']}")
            for p in q.get("papers", []):
                lines.append(f"  - {p['title']} [{p['source']}]")
                lines.append(f"    {p['url']}")
            lines.append("")

        if not lines:
            return "No queries generated. Check capabilities with project_capabilities()."
        return "\n".join(lines)

    @mcp.tool()
    async def find_papers(query: str, max_results: int = 20, engines: str = "") -> str:
        """Search for research papers across multiple sources.

        Searches arxiv and Semantic Scholar in parallel, deduplicates results.
        Pass comma-separated engine names to filter: "arxiv", "semantic_scholar"
        Use fetch_paper(url) to ingest any interesting results.
        """
        from researcher.search_engines import search_papers

        engine_list = [e.strip() for e in engines.split(",") if e.strip()] or None
        try:
            results = await search_papers(query, engines=engine_list, max_results=max_results)
        except Exception as e:
            return f"Search failed: {e}"

        if not results:
            return f"No papers found for: {query}"

        lines = [f"Found {len(results)} papers for '{query}':\n"]
        for i, r in enumerate(results, 1):
            authors = ", ".join(r.metadata.get("authors", [])[:3])
            if len(r.metadata.get("authors", [])) > 3:
                authors += f" +{len(r.metadata['authors']) - 3} more"
            lines.append(f"{i}. **{r.title}** [{r.source}]")
            if authors:
                lines.append(f"   {authors}")
            if r.content:
                lines.append(f"   {r.content[:200]}...")
            lines.append(f"   {r.url}")
            lines.append("")

        return "\n".join(lines)

    @mcp.tool()
    async def consume_research_request(
        topic: str,
        audience: str = "",
        branch: str = "",
        priority: str = "medium",
        rationale: str = "",
        suggested_sources: str = "",
        max_results: int = 8,
        auto_fetch: bool = False,
        auto_distill: bool = False,
    ) -> str:
        """Translate a structured research request into searches/fetches."""
        result = await pipeline.consume_research_request(
            topic=topic,
            audience=audience,
            branch=branch,
            priority=priority,
            rationale=rationale,
            suggested_sources=[s.strip() for s in suggested_sources.split(",") if s.strip()],
            max_results=max_results,
            auto_fetch=auto_fetch,
            auto_distill=auto_distill,
        )
        papers = result.get("papers", [])
        if not papers:
            return f"No papers found for: {result['query']}"

        lines = [
            f"Research request: {topic}",
            f"Query: {result['query']}",
            f"Results: {len(papers)}",
        ]
        for idx, paper in enumerate(papers, 1):
            lines.append(f"{idx}. {paper['title']} [{paper['source']}]")
            lines.append(f"   {paper['url']}")
        if result.get("ingested_entry_ids"):
            lines.append(f"Ingested: {', '.join(result['ingested_entry_ids'])}")
        if result.get("distilled_count"):
            lines.append(f"Distilled: {result['distilled_count']}")
        return "\n".join(lines)

    @mcp.tool()
    async def browse_feeds(query: str = "", feeds: str = "", relevant_only: bool = False) -> str:
        """Browse RSS feeds. query filters by keyword. relevant_only=true
        pre-filters by embedding relevance to configured projects.
        """
        from researcher.rss import fetch_all_feeds

        feed_list = [f.strip() for f in feeds.split(",") if f.strip()] or None
        # .get, not bracket-index: browse_feeds must keep working for a
        # pipeline/config shim that has no db_path (RSS browsing itself
        # doesn't need the knowledge DB) -- fetch_all_feeds already treats
        # db_path=None as "no persistent registry, use DEFAULT_FEEDS/
        # implicit OPML" (codex finding on PR #71, round 5).
        raw_db_path = pipeline.config.get("db_path")
        entries = await fetch_all_feeds(
            feed_list, db_path=str(raw_db_path) if raw_db_path else None,
        )

        if query:
            keywords = query.lower().split()
            entries = [
                e for e in entries
                if any(kw in f"{e.title} {e.content}".lower() for kw in keywords)
            ]

        # RR-9: Relevance pre-filtering
        if relevant_only and entries:
            scored = []
            for e in entries[:100]:  # Cap embedding calls
                text = f"{e.title}\n{e.content[:200]}"
                is_rel, scores = await pipeline.relevance.is_relevant(e.title, text)
                if is_rel:
                    max_score = max(scores.values()) if scores else 0
                    scored.append((e, max_score))
            scored.sort(key=lambda x: -x[1])
            entries = [e for e, _ in scored]

        if not entries:
            return f"No posts{f' for: {query}' if query else ''}."

        lines = [f"{len(entries)} posts{f' matching \"{query}\"' if query else ''}"]
        for i, e in enumerate(entries[:30], 1):
            pub = e.metadata.get("published", "")[:10]
            lines.append(f"{i}. [{e.source}] {truncate(e.title, 80)} {pub}")
            lines.append(f"   {e.url}")

        if len(entries) > 30:
            lines.append(f"... +{len(entries) - 30} more")

        return "\n".join(lines)

    _feed_store_cache: list = []

    _FEED_REGISTRY_UNAVAILABLE = "error: feed registry unavailable (no db_path configured on this pipeline)"

    def _feed_store():
        # Cached across calls in this process — FeedStore.__init__ runs
        # _init_schema() (CREATE TABLE/INDEX) and opens/closes a connection
        # on every construction, which is unnecessary overhead for a
        # register/list/get/update/disable sequence in the same process
        # (Copilot finding on PR #71 round 5).
        #
        # Returns None when pipeline.config has no db_path, rather than
        # raising — a pipeline/config shim without one is a real, existing
        # shape in this codebase (tests/test_brief_on.py's _FakePipeline);
        # every caller below must return a clean "error: ..." envelope for
        # that case rather than crash with an uncaught KeyError (codex
        # finding on PR #71, round 7 of the final pre-merge check).
        if not _feed_store_cache:
            db_path = pipeline.config.get("db_path")
            if not db_path:
                return None

            from researcher.feed_store import FeedStore
            from researcher.rss import _seed_source

            store = FeedStore(str(db_path))
            # Seed on first use here too — otherwise a brand-new db_path
            # leaves list_feeds/get_feed/update_feed/disable_feed operating
            # on an empty registry until some unrelated call path like
            # browse_feeds happens to trigger _load_feeds_from_store's own
            # seeding first (codex finding on PR #71). Use the SAME seed
            # source rss.py's loader uses (feeds.opml when present, else
            # DEFAULT_FEEDS) — seeding from DEFAULT_FEEDS here regardless
            # would make the registry's initial contents depend on which
            # tool happens to run first (codex finding on PR #71, round 4
            # of the final pre-merge check).
            store.seed_if_empty(_seed_source())
            _feed_store_cache.append(store)
        return _feed_store_cache[0]

    @mcp.tool()
    def register_feed(name: str, url: str, source: str, metadata: str = "") -> str:
        """Add a feed to the persistent registry (fr_researcher_b8b5c008).
        No PR/restart needed — browse_feeds picks it up on the next call.
        metadata is an optional JSON object string.
        """
        from researcher.feed_store import FeedError

        store = _feed_store()
        if store is None:
            return _FEED_REGISTRY_UNAVAILABLE
        meta = {}
        if metadata:
            meta, err = _parse_feed_metadata(metadata)
            if err:
                return f"error: {err}"
        try:
            feed = store.register_feed(name=name, url=url, source=source, metadata=meta)
        except FeedError as e:
            return f"error: {e}"
        return f"registered {feed['feed_id']}: {feed['name']} ({feed['url']})"

    @mcp.tool()
    def list_feeds(enabled_only: bool = True) -> str:
        """List feeds in the persistent registry."""
        store = _feed_store()
        if store is None:
            return _FEED_REGISTRY_UNAVAILABLE
        feeds = store.list_feeds(enabled_only=enabled_only)
        if not feeds:
            return "No feeds registered."
        lines = [f"{len(feeds)} feed(s)"]
        for f in feeds:
            status = "enabled" if f["enabled"] else "disabled"
            lines.append(f"{f['feed_id']} | {f['name']} | {f['source']} | {status} | {f['url']}")
        return "\n".join(lines)

    @mcp.tool()
    def get_feed(feed_id: str) -> str:
        """Look up a single feed by id."""
        store = _feed_store()
        if store is None:
            return _FEED_REGISTRY_UNAVAILABLE
        feed = store.get_feed(feed_id)
        if feed is None:
            return f"error: unknown feed_id {feed_id!r}"
        status = "enabled" if feed["enabled"] else "disabled"
        return f"{feed['feed_id']} | {feed['name']} | {feed['source']} | {status} | {feed['url']}"

    @mcp.tool()
    def update_feed(feed_id: str, name: str = "", url: str = "", source: str = "", metadata: str = "") -> str:
        """Edit a feed's fields in place. Omitted args are left unchanged."""
        store = _feed_store()
        if store is None:
            return _FEED_REGISTRY_UNAVAILABLE
        fields: dict = {}
        if name:
            fields["name"] = name
        if url:
            fields["url"] = url
        if source:
            fields["source"] = source
        if metadata:
            meta, err = _parse_feed_metadata(metadata)
            if err:
                return f"error: {err}"
            fields["metadata"] = meta
        if not fields:
            return "error: no fields to update"
        from researcher.feed_store import FeedError

        try:
            feed = store.update_feed(feed_id, **fields)
        except FeedError as e:
            return f"error: {e}"
        if feed is None:
            return f"error: unknown feed_id {feed_id!r}"
        return f"updated {feed['feed_id']}: {feed['name']} ({feed['url']})"

    @mcp.tool()
    def disable_feed(feed_id: str) -> str:
        """Soft-delete a feed (enabled=0). Preserves history; browse_feeds
        and list_feeds(enabled_only=True) stop returning it. Reversible
        via enable_feed.
        """
        store = _feed_store()
        if store is None:
            return _FEED_REGISTRY_UNAVAILABLE
        ok = store.disable_feed(feed_id)
        if not ok:
            return f"error: unknown feed_id {feed_id!r}"
        return f"disabled {feed_id}"

    @mcp.tool()
    def enable_feed(feed_id: str) -> str:
        """Re-enable a feed previously disabled via disable_feed. Without
        this, disabling was irreversible through the public tools -- the
        row stays under the unique url index, so register_feed can't be
        used to add it back either (codex finding on PR #71, round 5).
        """
        from researcher.feed_store import FeedError

        store = _feed_store()
        if store is None:
            return _FEED_REGISTRY_UNAVAILABLE
        try:
            feed = store.update_feed(feed_id, enabled=True)
        except FeedError as e:
            return f"error: {e}"
        if feed is None:
            return f"error: unknown feed_id {feed_id!r}"
        return f"enabled {feed['feed_id']}: {feed['name']} ({feed['url']})"

    @mcp.tool()
    def find_relevant(query: str, project: str = "", detail: str = "brief") -> str:
        """Search papers by topic. detail: compact|brief|full.

        When ``project`` is set, results are filtered to entries scored
        above the pipeline's relevance threshold for that project (using
        ``entry.metadata['relevance_scores']``).
        """
        results = pipeline.search(query, limit=10)
        if project and results:
            threshold = pipeline.relevance.threshold
            results = [
                e for e in results
                if (e.metadata or {}).get("relevance_scores", {}).get(project, 0) >= threshold
            ]
        if not results:
            return f"No papers found for: {query}"

        def compact():
            return "\n".join(
                f"id={_compact_field(e.id, 40)}|title={_compact_field(e.title, 60)}"
                for e in results
            )

        def brief():
            lines = [f"{len(results)} results for '{query}'"]
            for entry in results:
                tags = ", ".join(entry.tags or [])
                lines.append(f"[{entry.id}] {entry.title}")
                if tags:
                    lines.append(f"  {tags}")
            return "\n".join(lines)

        def full():
            lines = [f"Found {len(results)} results for '{query}':\n"]
            for entry in results:
                lines.append(f"[{entry.id}] {entry.title}")
                lines.append(f"  Tags: {', '.join(entry.tags or [])}")
                preview = entry.content[:150].replace("\n", " ")
                lines.append(f"  {preview}...")
                lines.append("")
            return "\n".join(lines)

        return format_response(compact, brief, full, detail)

    @mcp.tool()
    def reading_list(detail: str = "brief") -> str:
        """Show ingested papers. detail='brief' (counts only) or 'full' (all titles)."""
        rl = pipeline.get_reading_list()
        pending = rl.get("pending", [])
        distilled = rl.get("distilled", [])
        failed = rl.get("failed", [])
        skipped = rl.get("skipped", [])

        def brief():
            parts = [f"pending:{len(pending)} distilled:{len(distilled)} failed:{len(failed)} skipped:{len(skipped)}"]
            if pending:
                parts.append("PENDING:")
                for p in pending:
                    parts.append(f"  {p['entry_id']} | {truncate(p['title'], 70)}")
            return "\n".join(parts)

        def full():
            lines = []
            for label, items in [("PENDING", pending), ("DISTILLED", distilled), ("SKIPPED", skipped), ("FAILED", failed)]:
                if items:
                    lines.append(f"{label} ({len(items)})")
                    for p in items:
                        lines.append(f"  {p['entry_id']} | {truncate(p['title'], 70)}")
            return "\n".join(lines) if lines else "No papers ingested."

        return brief_or_full(brief, full, detail=detail)

    @mcp.tool()
    def paper_context(query: str, detail: str = "brief") -> str:
        """Paper context for prompt injection. detail: compact|brief|full."""
        raw = pipeline.get_paper_context(query)

        def compact():
            # Extract just paper titles from the raw context
            lines = []
            for line in raw.split("\n"):
                line = line.strip()
                if line.startswith("[") and "]" in line:
                    lines.append(truncate(line, 80))
                if len(lines) >= 3:
                    break
            return "\n".join(lines) if lines else truncate(raw, 100)

        def brief():
            return truncate(raw, 2000)

        def full():
            return raw

        return format_response(compact, brief, full, detail)

    @mcp.tool()
    def paper_digest(hours: float = 24) -> str:
        """Show recent research activity digest."""
        entries = pipeline.digest.get_since(hours=hours)
        if not entries:
            return f"No research activity in the last {hours} hours."

        lines = [f"Research activity (last {hours}h): {len(entries)} events\n"]
        for entry in entries:
            lines.append(f"- {entry.summary}")
            if entry.tags:
                lines.append(f"  Tags: {', '.join(entry.tags)}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Worker tools
    # ------------------------------------------------------------------

    @mcp.tool()
    async def start_distillation(batch_size: int = 0) -> str:
        """Start processing the distillation queue.

        Processes pending papers sequentially (summarize + extract + assess).
        batch_size=0 means process all pending. Otherwise process N papers.
        Returns progress when done.
        """
        # Reclaim papers orphaned by a dead distiller before the queue-depth
        # check — otherwise a queue holding only crashed-owner PROCESSING rows
        # reports 0 pending and returns early, never draining them (bug abfe679b).
        pipeline.recover_stalled_processing()
        pending = worker.count_pending()
        if pending == 0:
            return "No pending papers to distill."

        limit = batch_size if batch_size > 0 else None
        target = min(pending, batch_size) if batch_size > 0 else pending

        stats = await worker.run_batch(limit=limit)
        return (
            f"Distillation complete.\n"
            f"  Processed: {stats['processed']}\n"
            f"  Failed: {stats['failed']}\n"
            f"  Remaining: {worker.count_pending()}"
        )

    @mcp.tool()
    def worker_status() -> str:
        """Check distillation worker status and queue depth."""
        s = worker.stats
        return (
            f"Worker running: {s['running']}\n"
            f"Pending: {s['pending']}\n"
            f"Processed: {s['processed']}\n"
            f"Failed: {s['failed']}\n"
            f"Batch items pending: {pipeline.batches.pending_count()}"
        )

    # ------------------------------------------------------------------
    # Re-run batches (fr_khonliang-researcher_fa5a63c8)
    # ------------------------------------------------------------------

    def _batch_line(b: dict) -> str:
        c = b["counts"]
        eta = f", eta {b['eta_secs'] // 60}m" if b.get("eta_secs") else ""
        return (f"{b['id']} {b['status']} {b['operation']}/{b['selector']}: "
                f"{c.get('ok', 0)} ok, {c.get('failed', 0)} failed, "
                f"{c.get('skipped', 0)} skipped, {b['remaining']}/{b['total']} left{eta}")

    def _batch_call(fn, batch_id: str) -> str:
        try:
            return _batch_line(fn(batch_id.strip()))
        except KeyError:
            return f"Error: no batch {batch_id}"
        except ValueError as exc:
            return f"Error: {exc}"

    @mcp.tool()
    def create_batch(operation: str, selector: str, params: Optional[dict] = None,
                     note: str = "", dry_run: bool = False) -> str:
        """Re-run an operation over stored entries, durably and resumably.

        operation: distill | reextract_triples (extractor only, keeps the
        summary) | reassess (project assessments from the stored summary).
        selector + params: zero_triples {min_chars=1000} | status {status} |
        summarized_before {before: ISO date} | idea {idea_id} | ids {ids: [...]}.
        The matching ids are snapshotted now; the distill worker runs them one
        at a time when no new ingest is waiting, and resumes after a restart.
        An entry that no longer matches when its turn comes is skipped.
        dry_run: only count the matches.
        """
        params = params or {}
        try:
            if dry_run:
                return f"{len(pipeline.batches.select(selector, params))} entries match"
            return _batch_line(pipeline.batches.create(operation, selector, params, note))
        except ValueError as exc:
            return f"Error: {exc}"

    @mcp.tool()
    def batch_status(batch_id: str, detail: str = "brief") -> str:
        """Progress of a batch. detail: brief | full (JSON with failures)."""
        try:
            status = pipeline.batches.status(batch_id.strip(), failures=50 if detail == "full" else 5)
        except KeyError:
            return f"Error: no batch {batch_id}"
        if detail == "full":
            return json.dumps(status, indent=2)
        lines = [_batch_line(status)]
        lines += [f"  failed {f['entry_id']}: {f['error']}" for f in status["failed"]]
        return "\n".join(lines)

    @mcp.tool()
    def list_batches(status: str = "") -> str:
        """Batches, newest first. status: running | paused | cancelled | done | '' (all)."""
        batches = pipeline.batches.list(status.strip())
        return "\n".join(_batch_line(b) for b in batches) or "No batches."

    @mcp.tool()
    def pause_batch(batch_id: str) -> str:
        """Stop handing a running batch's items to the worker."""
        return _batch_call(pipeline.batches.pause, batch_id)

    @mcp.tool()
    def resume_batch(batch_id: str) -> str:
        """Resume a paused batch."""
        return _batch_call(pipeline.batches.resume, batch_id)

    @mcp.tool()
    def cancel_batch(batch_id: str) -> str:
        """Cancel a batch; finished items keep their results."""
        return _batch_call(pipeline.batches.cancel, batch_id)

    @mcp.tool()
    def retry_failed_batch(batch_id: str) -> str:
        """Put a batch's failed items back in its queue."""
        return _batch_call(pipeline.batches.retry_failed, batch_id)


    @mcp.tool()
    async def score_relevance(entry_id: str, detail: str = "brief") -> str:
        """Score paper relevance to projects. detail: compact|brief|full."""
        scores = await pipeline.score_relevance(entry_id)
        if not scores:
            return f"Could not score {entry_id}. Check embedding model is available."

        entry = pipeline.knowledge.get(entry_id)
        title = entry.title if entry else entry_id
        threshold = pipeline.relevance.threshold
        max_score = max(scores.values())
        above = max_score >= threshold

        def compact():
            score_pairs = "|".join(
                f"{_compact_field(p, 30)}={s:.2f}"
                for p, s in sorted(scores.items(), key=lambda x: -x[1])
            )
            return f"{score_pairs}|status={'above' if above else 'below'}|threshold={threshold:.2f}"

        def brief():
            lines = [f"{title}"]
            for project, score in sorted(scores.items(), key=lambda x: -x[1]):
                lines.append(f"  {project}: {score:.2f}")
            lines.append(f"threshold={threshold:.2f} {'above' if above else 'below'}")
            return "\n".join(lines)

        def full():
            lines = [f"# Relevance: {title}\n"]
            for project, score in sorted(scores.items(), key=lambda x: -x[1]):
                bar = "=" * int(score * 20)
                lines.append(f"  {project:15s} {score:.2f} |{bar}")
            if above:
                lines.append(f"\nAbove threshold ({threshold:.2f}) — will be distilled.")
            else:
                lines.append(f"\nBelow threshold ({threshold:.2f}) — would be skipped by worker.")
            return "\n".join(lines)

        return format_response(compact, brief, full, detail)

    # ------------------------------------------------------------------
    # Idea tools
    # ------------------------------------------------------------------

    @mcp.tool()
    async def ingest_idea(text: str, source_label: str = "") -> str:
        """Ingest informal text (LinkedIn post, tweet, blog snippet, thought).

        Decomposes the text into researchable claims and search queries.
        Returns the idea ID for use with research_idea and brief_idea.
        """
        try:
            idea_id = await write_pipeline.ingest_idea(text, source_label)
        except RuntimeError as e:
            return f"Failed: {e}"

        entry = pipeline.knowledge.get(idea_id)
        if not entry:
            return f"Idea stored as {idea_id}."

        claims = entry.metadata.get("claims", [])
        queries = entry.metadata.get("search_queries", [])

        lines = [
            f"# Idea: {entry.title}",
            f"ID: {idea_id}",
            f"\n## Claims ({len(claims)})",
        ]
        for c in claims:
            lines.append(f"- {c}")
        lines.append(f"\n## Search Queries ({len(queries)})")
        for q in queries:
            lines.append(f"- {q}")
        lines.append(f"\nNext: call research_idea('{idea_id}') to find papers.")
        return "\n".join(lines)

    @mcp.tool()
    async def research_idea(idea_id: str, max_papers: int = 10, auto_distill: bool = True) -> str:
        """Search for papers backing an idea's claims, fetch and distill them.

        Runs all search queries from the idea in parallel, deduplicates,
        links hits already in the store, fetches up to max_papers new ones,
        and optionally distills linked papers not yet distilled. Links are
        appended to earlier ones, never replaced.
        """
        stats = await pipeline.research_idea(idea_id, max_papers, auto_distill)
        if "error" in stats:
            return f"Error: {stats['error']}"

        lines = [
            f"idea {idea_id} | queries {stats['queries_run']} | found {stats['papers_found']}"
            f" | new {stats['papers_new']} | existing {stats['papers_existing']}"
            f" | linked {stats['papers_linked']} | distilled {stats['papers_distilled']}"
            f" | distilling {stats['papers_distilling']} | fetch failed {stats['fetch_failures']}",
        ]
        failures = stats["distill_failures"]
        if failures:
            lines.append(f"Distill failed ({len(failures)}):")
            lines.extend(f"- {f['entry_id']} | {f['reason']}" for f in failures)
        lines.append(f"Next: brief_idea('{idea_id}')")
        return "\n".join(lines)

    @mcp.tool()
    def link_paper_to_idea(idea_id: str, papers: str) -> str:
        """Link papers already in the store to an idea so brief_idea uses them.

        papers: comma-separated entry IDs or stored paper URLs. Does not
        fetch; ingest unknown URLs with fetch_paper first. Appends to the
        idea's existing links.
        """
        refs = [p.strip() for p in papers.split(",") if p.strip()]
        if not refs:
            return "No papers provided."
        result = pipeline.link_papers_to_idea(idea_id, refs)
        if "error" in result:
            return f"Error: {result['error']}"
        lines = [
            f"idea {idea_id} | linked {len(result['linked'])}"
            f" | already {len(result['already'])} | not found {len(result['missing'])}"
        ]
        if result["linked"]:
            lines.append(f"Linked: {', '.join(result['linked'])}")
        if result["missing"]:
            lines.append(f"Not found: {', '.join(result['missing'])}")
        return "\n".join(lines)

    @mcp.tool()
    async def brief_idea(idea_id: str) -> str:
        """Synthesize a brief evaluating an idea's claims against found literature.

        Analyzes linked papers and produces a claim-by-claim assessment:
        which claims are supported, contradicted, or unaddressed.
        """
        return await pipeline.brief_idea(idea_id)

    # ------------------------------------------------------------------
    # Graph + Matrix tools
    # ------------------------------------------------------------------

    @mcp.tool()
    def concept_matrix(min_connections: int = 2, max_concepts: int = 30) -> str:
        """Show a concept × paper matrix.

        Rows are concepts/methods, columns are papers. Shows which papers
        cover which concepts, with relationship types and confidence scores.
        Good for finding coverage gaps and seeing concept density.
        """
        from khonliang_researcher import build_concept_matrix, format_matrix

        matrix_data = build_concept_matrix(
            pipeline.triples,
            min_connections=min_connections,
            max_entities=max_concepts,
        )
        if not matrix_data["entities"]:
            return "No concept matrix data. Distill some papers first."
        return format_matrix(matrix_data, pipeline.knowledge, pipeline.triples)

    @mcp.tool()
    def concept_tree(concept: str, depth: int = 4, branches: int = 3) -> str:
        """Trace a concept's connections through the knowledge graph.

        Shows a tree of related concepts connected through papers:
            GRPO
            ├── improved_by → MAGRPO
            │   ├── applied_to → LLM Collaboration
            │   └── extends → C3
            └── used_by → ConsensusEngine

        Like a LinkedIn connection graph for research concepts.
        """
        from khonliang_researcher import build_concept_graph, trace_chain

        graph = build_concept_graph(pipeline.triples, knowledge=pipeline.knowledge)
        return trace_chain(graph, concept, max_depth=depth, max_branches=branches)

    @mcp.tool()
    async def concept_index(limit: int = 40) -> str:
        """Cheap concept catalog — first call of the two-call retrieval contract.

        Returns a token-small list of concepts + one-line descriptions (drawn
        from each concept's own graph relations). Scan this, pick the closest
        concept(s), then issue ONE batched ``concept_expand`` — instead of a flat
        top-k chunk dump. Descriptions are relation summaries, not full text.

        Format: ``id | description | docs=N conn=N`` (one line per concept).
        """
        entries = await pipeline.concept_index(limit=limit)
        if not entries:
            return "No concepts. Distill some papers first."
        lines = []
        for e in entries:
            meta = e.get("meta") or {}
            tags = []
            if meta.get("documents"):
                tags.append(f"docs={meta['documents']}")
            if meta.get("connections"):
                tags.append(f"conn={meta['connections']}")
            suffix = f"  {' '.join(tags)}" if tags else ""
            lines.append(f"{e['id']} | {e['description']}{suffix}")
        return "\n".join(lines)

    @mcp.tool()
    async def get_passage(passage_id: str) -> str:
        """One stored passage by id — the paragraph a ``paper:<id>#<passage_id>`` citation points at.

        Returns the passage text with its paper, section path and offsets;
        never the whole paper. Orphaned passages (text no longer in the
        current version of the paper) are returned and marked.
        """
        p = pipeline.passages.get_passage(passage_id.strip())
        if p is None:
            return f"No passage {passage_id}"
        parent = pipeline.knowledge.get(p.entry_id, content=False)
        title = parent.title if parent else p.entry_id
        status = "" if p.status == "active" else f" [{p.status}]"
        return (
            f"{title} § {p.path}{status}\n"
            f"paper:{p.entry_id}#{p.passage_id} chars {p.char_start}-{p.char_end}\n\n"
            f"{p.text}"
        )

    @mcp.tool()
    async def backfill_passages(force: bool = False, limit: int = 0) -> str:
        """Split stored papers into addressable passages.

        By default only papers without passages; ``force`` re-syncs every
        paper (existing passage ids are kept). ``limit`` > 0 caps how many
        papers are processed in this call. Trusted origins only.
        """
        if not origin_is_trusted():
            return "Only a trusted origin can backfill passages."
        stats = pipeline.backfill_passages(force=force, limit=limit or None)
        return (
            f"papers {stats['papers']} | skipped {stats['skipped']} | passages {stats['passages']} "
            f"| new {stats['minted']} | orphaned {stats['orphaned']}"
        )

    @mcp.tool()
    async def concept_expand(ids: str, depth: int = 1) -> str:
        """Batched nearest-match expansion — second call of the two-call contract.

        ``ids``: comma-separated concept ids from ``concept_index`` (>=1; batch
        several in ONE call). For each, returns matching KnowledgeStore sections
        (RAG detail) + connected concepts out to ``depth`` hops.

        This is the unified entry point over concept_tree + knowledge_search:
        catalog + on-demand detail << chunk stuffing.
        """
        from researcher.util import split_csv

        id_list = split_csv(ids)
        if not id_list:
            return "No ids. Call concept_index first, then pass comma-separated ids."
        result = await pipeline.concept_expand(id_list, depth=depth)
        if not result:
            return f"No matching concepts for: {ids}"
        blocks = []
        for cid, data in result.items():
            block = [f"## {data['id']}"]
            detail = data.get("detail") or "(no sections)"
            block.append(detail)
            connected = data.get("connected") or []
            if connected:
                conn = "; ".join(
                    f"{c['id']}"
                    + (f" ({c['relation']})" if c.get("relation") else "")
                    + f" @{c['depth']}"
                    for c in connected
                )
                block.append(f"connected: {conn}")
            blocks.append("\n".join(block))
        return "\n\n".join(blocks)

    @mcp.tool()
    def concept_path(start: str, end: str) -> str:
        """Find how two concepts connect through the knowledge graph.

        Traces paths from start → end through intermediate concepts.
        Shows the chain of papers and relationships connecting them.
        """
        from khonliang_researcher import (
            build_concept_graph,
            find_paths,
            format_entity_suggestions,
            suggest_entities,
        )

        graph = build_concept_graph(pipeline.triples, knowledge=pipeline.knowledge)
        paths = find_paths(graph, start, end)
        if not paths:
            suggestion_lines = []
            if start not in graph:
                start_suggestions = format_entity_suggestions(suggest_entities(graph, start))
                if start_suggestions:
                    suggestion_lines.append(f"Start {start_suggestions}")
            if end not in graph:
                end_suggestions = format_entity_suggestions(suggest_entities(graph, end))
                if end_suggestions:
                    suggestion_lines.append(f"End {end_suggestions}")
            suffix = "\n" + "\n".join(suggestion_lines) if suggestion_lines else ""
            return f"No path found from '{start}' to '{end}'." + suffix

        lines = [f"Found {len(paths)} path(s) from '{start}' to '{end}':\n"]
        for i, path in enumerate(paths[:5], 1):
            chain = " → ".join(
                f"{node} —[{pred}]→ {target}"
                for node, pred, target in path
            )
            lines.append(f"  {i}. {chain}")
        return "\n".join(lines)

    @mcp.tool()
    def concept_taxonomy(
        audience: str = "",
        universal_concepts: str = "",
        limit: int = 50,
        detail: str = "brief",
    ) -> str:
        """Audience-scoped concept taxonomy. detail: compact|brief|full.

        Groups existing graph nodes into deterministic taxonomy buckets with
        stable codes, and links domain-specific concepts to universal parents
        when ``universal_concepts`` names those parent patterns.
        """
        from khonliang_researcher import build_concept_graph, build_concept_taxonomy
        from researcher.util import split_csv

        graph = build_concept_graph(pipeline.triples, knowledge=pipeline.knowledge)
        taxonomy = build_concept_taxonomy(
            graph,
            universal_concepts=split_csv(universal_concepts),
        )
        return _format_concept_taxonomy_limited(
            taxonomy,
            audience=audience,
            detail=detail,
            limit=limit,
        )

    @mcp.tool()
    def investigation_workspace(
        seeds: str,
        label: str = "",
        branches: str = "",
        depth: int = 2,
        branches_per_node: int = 4,
        detail: str = "brief",
    ) -> str:
        """Create a temporary branchable evidence workspace. detail: compact|brief|full.

        Branch specs use ``label:seed one,seed two`` and may be separated by
        semicolons. The workspace references corpus papers one-way so the
        long-lived library graph is not polluted by exploratory labels.
        """
        from khonliang_researcher import (
            build_investigation_workspace,
            format_investigation_workspace,
        )
        from researcher.util import parse_branch_specs

        workspace = build_investigation_workspace(
            pipeline.triples,
            seeds=seeds,
            label=label,
            branch_specs=parse_branch_specs(branches),
            knowledge=pipeline.knowledge,
            max_depth=depth,
            max_branches=branches_per_node,
        )
        return format_investigation_workspace(workspace, detail=detail)

    @mcp.tool()
    def concepts_for_project(project: str, min_score: float = 0.4, limit: int = 30, detail: str = "brief") -> str:
        """Concepts relevant to a project. detail: compact|brief|full."""
        from khonliang_researcher import build_project_scores

        scores = build_project_scores(pipeline.knowledge, pipeline.triples)
        ranked = []
        for concept, proj_scores in scores.items():
            score = proj_scores.get(project, 0)
            if score >= min_score:
                ranked.append((concept, score, proj_scores))

        if not ranked:
            return f"No concepts for '{project}' above {min_score:.0%}."

        ranked.sort(key=lambda x: -x[1])
        ranked = ranked[:limit]

        def compact():
            top = ranked[:5]
            return "\n".join(f"{c}:{s:.0%}" for c, s, _ in top)

        def brief():
            top = ranked[:15]
            lines = [f"{project} concepts ({len(ranked)})"]
            for concept, score, _ in top:
                lines.append(f"  {concept}: {score:.0%}")
            return "\n".join(lines)

        def full():
            lines = [f"## Concepts for {project} ({len(ranked)} above {min_score:.0%})\n"]
            for concept, score, all_scores in ranked:
                other = ", ".join(
                    f"{p}:{s:.0%}" for p, s in sorted(all_scores.items(), key=lambda x: -x[1])
                    if p != project
                )
                lines.append(f"- **{concept}** ({score:.0%})")
                if other:
                    lines.append(f"  Also: {other}")
            return "\n".join(lines)

        return format_response(compact, brief, full, detail)

    @mcp.tool()
    def concept_map_freshness(detail: str = "brief") -> str:
        """Freshness signal for the concept graph relative to distilled papers.

        Cheap — aggregate queries only, no corpus scan. Consumers (e.g.
        developer's milestone planner) use this to decide whether current
        concept neighborhoods are fresh enough to drive sequencing, or
        whether to trigger a re-ingestion first.

        detail=compact  pipe-delimited key=value, for agent loops
        detail=brief    structured summary (default)
        detail=full     same summary plus raw timestamps
        """
        f = pipeline.concept_map_freshness()

        def compact():
            return (
                f"fresh={str(f['fresh']).lower()}|"
                f"pending={f['pending_distilled']}|"
                f"triples={f['totals']['triples']}|"
                f"distilled={f['totals']['distilled_papers']}"
            )

        def brief():
            lag = f["lag_seconds"]
            activity_txt = f"{lag / 3600:.1f}h ago" if lag is not None else "none yet"
            status = "fresh" if f["fresh"] else f"stale ({f['pending_distilled']} pending)"
            return (
                f"Concept map: {status}\n"
                f"  triples: {f['totals']['triples']}\n"
                f"  distilled papers: {f['totals']['distilled_papers']}\n"
                f"  last triple activity: {activity_txt}"
            )

        def full():
            return json.dumps(f, indent=2, default=str)

        return format_response(compact, brief, full, detail)

    # ------------------------------------------------------------------
    # Synergize tools
    # ------------------------------------------------------------------

    @mcp.tool()
    async def synergize_concepts(min_score: float = 0.5, max_concepts: int = 10, detail: str = "brief") -> str:
        """Find conceptual connections, return bundles (no FRs). detail: compact|brief|full.

        Generic concept bundling — groups related concepts based on shared
        themes, methods, or complementary findings. What to DO with the
        bundles (FRs, research leads) is the caller's decision.
        """
        result = await pipeline.synergize_concepts(min_score=min_score, max_concepts=max_concepts)
        if "error" in result:
            raw = result.get("raw", "")
            return f"Error: {result['error']}\n{raw}" if raw else f"Error: {result['error']}"

        bundles = result.get("bundles", [])
        count = result.get("concept_count", 0)
        papers = result.get("paper_count", 0)

        def compact():
            names = [b.get("name", "?") for b in bundles] if isinstance(bundles, list) else []
            return f"bundles={count}|papers={papers}|" + "; ".join(names[:5])

        def brief():
            if not isinstance(bundles, list):
                return str(bundles)
            lines = [f"{count} concept bundles from {papers} papers"]
            for b in bundles:
                strength = b.get("strength", 0)
                lines.append(f"\n{b.get('name', '?')} (strength: {strength:.0%})")
                lines.append(f"  concepts: {', '.join(b.get('concepts', []))}")
                lines.append(f"  {b.get('summary', '')}")
            return "\n".join(lines)

        def full():
            if not isinstance(bundles, list):
                return str(bundles)
            lines = [f"{count} concept bundles from {papers} papers"]
            for b in bundles:
                strength = b.get("strength", 0)
                lines.append(f"\n## {b.get('name', '?')} (strength: {strength:.0%})")
                lines.append(f"Concepts: {', '.join(b.get('concepts', []))}")
                lines.append(f"Connection: {b.get('connection', '?')}")
                lines.append(f"Summary: {b.get('summary', '')}")
                papers_list = b.get("papers", [])
                if papers_list:
                    lines.append(f"Papers: {', '.join(papers_list)}")
            return "\n".join(lines)

        return format_response(compact, brief, full, detail)

    @mcp.tool()
    async def synergize(min_score: float = 0.5, max_concepts: int = 10, detail: str = "brief") -> str:
        """[DEPRECATED] Classify concepts and return candidate FRs. detail: compact|brief|full.

        Researcher is the knowledge layer; FR generation belongs to developer.
        Use `synergize_concepts` for concept bundles. This compatibility
        function no longer writes researcher-owned FR records.
        """
        result = await pipeline.synergize(min_score=min_score, max_concepts=max_concepts)

        # Visible deprecation notice for MCP consumers — Python warnings don't
        # cross the bus. Prepended to every response so callers see it at use.
        _DEPRECATION_NOTICE = (
            "[deprecated] researcher.synergize returns candidate FR text only "
            "and no longer writes researcher FR records. Use synergize_concepts "
            "for bundles; developer owns accepted FRs.\n\n"
        )

        if "error" in result:
            raw = result.get("raw", "")
            error_txt = f"Error: {result['error']}\n\n{raw}" if raw else f"Error: {result['error']}"
            return _DEPRECATION_NOTICE + error_txt

        concepts = result["concept_count"]
        fr_count = result["fr_count"]
        classifications = result["classifications"]

        def compact():
            fr_titles = []
            for item in classifications:
                for fr in item.get("feature_requests", []):
                    fr_titles.append(truncate(fr.get("title", "?"), 50))
            return f"concepts={concepts}|frs={fr_count}|" + "; ".join(fr_titles[:5])

        def brief():
            lines = [f"{concepts} concepts, {fr_count} FRs"]
            for item in classifications:
                concept = item.get("concept", "?")
                cls = item.get("classification", "?")
                targets = ",".join(item.get("targets", []))
                lines.append(f"\n{concept} -> {cls} [{targets}]")
                for fr in item.get("feature_requests", []):
                    lines.append(f"  [{fr.get('priority','med')}] {fr.get('title','?')} -> {fr.get('target','?')}")
            return "\n".join(lines)

        def full():
            lines = [f"{concepts} concepts, {fr_count} FRs"]
            for item in classifications:
                concept = item.get("concept", "?")
                cls = item.get("classification", "?")
                targets = ",".join(item.get("targets", []))
                lines.append(f"\n{concept} -> {cls} [{targets}]")
                for fr in item.get("feature_requests", []):
                    lines.append(f"  [{fr.get('priority','med')}] {fr.get('title','?')} -> {fr.get('target','?')}")
                    if fr.get("description"):
                        lines.append(f"    {truncate(fr['description'], 200)}")
                papers = item.get("backing_papers", [])
                if papers:
                    lines.append(f"  papers: {', '.join(str(p) for p in papers)}")
            return "\n".join(lines)

        return _DEPRECATION_NOTICE + format_response(compact, brief, full, detail)

    @mcp.tool()
    async def synergize_compare(min_score: float = 0.5, max_concepts: int = 10) -> str:
        """Compare self-distillation candidates. Shows per-candidate concept/FR counts and
        diversity metrics (overlap ratios) across N synergize outputs.

        Generates N candidates in parallel, selects the best, and reports
        summary statistics. Does not return full candidate texts (use synergize
        directly for the selected output).
        """
        result = await pipeline.synergize_compare(min_score=min_score, max_concepts=max_concepts)
        if "error" in result:
            raw = result.get("raw", "")
            return f"Error: {result['error']}\n{raw[:500]}" if raw else f"Error: {result['error']}"

        lines = [f"Selected candidate {result['selected']} of {result['n_candidates']}"]
        for c in result["candidates"]:
            status = f"{c['concepts']} concepts, {c['frs']} FRs" if c["valid"] else "parse error"
            marker = " <-" if c["candidate"] == result["selected"] else ""
            lines.append(f"  #{c['candidate']}: {status}{marker}")

        d = result["diversity"]
        lines.append(f"\nDiversity:")
        lines.append(f"  concepts: {d['unique_concepts']} unique, {d['shared_concepts']} shared ({d['concept_overlap']:.0%} overlap)")
        lines.append(f"  FRs: {d['unique_frs']} unique, {d['shared_frs']} shared ({d['fr_overlap']:.0%} overlap)")

        return "\n".join(lines)

    @mcp.tool()
    async def evaluate_capability(capability: str, detail: str = "brief") -> str:
        """Evaluate if a khonliang feature benefits researcher. detail: compact|brief|full."""
        result = await pipeline.evaluate_capability(capability)

        if "error" in result:
            return f"Error: {result['error']}\n{result.get('raw', '')}"

        applicable = result.get("applicable", "?")
        score = result.get("score", 0)

        def compact():
            return f"applicable={applicable}|score={score:.0%}|frs={len(result.get('suggested_frs', []))}"

        def brief():
            lines = [f"applicable:{applicable} score:{score:.0%} | {result.get('summary','')}"]
            for fr in result.get("suggested_frs", []):
                dep = f" (needs {fr['depends_on']})" if fr.get("depends_on") else ""
                lines.append(f"  FR [{fr.get('priority','?')}] {fr.get('title','?')}{dep}")
            return "\n".join(lines)

        def full():
            lines = [f"applicable:{applicable} score:{score:.0%} | {result.get('summary','')}"]
            for label, key in [("uses", "direct_uses"), ("improves", "improvements"), ("unlocks", "new_features")]:
                items = result.get(key, [])
                if items:
                    lines.append(f"{label}: {'; '.join(truncate(i, 80) for i in items)}")
            if result.get("integration_notes"):
                lines.append(f"integration: {truncate(result['integration_notes'], 150)}")
            for fr in result.get("suggested_frs", []):
                dep = f" (needs {fr['depends_on']})" if fr.get("depends_on") else ""
                lines.append(f"  FR [{fr.get('priority','?')}] {fr.get('title','?')}{dep}")
            return "\n".join(lines)

        return format_response(compact, brief, full, detail)

    # ------------------------------------------------------------------
    # Synthesis tools
    # ------------------------------------------------------------------

    @mcp.tool()
    async def synthesize_topic(topic: str, detail: str = "brief") -> str:
        """Synthesize papers on a topic. detail: compact|brief|full."""
        result = await synthesizer.topic_summary(topic)
        if not result.success:
            return result.content

        content = result.content
        count = result.paper_count

        def compact():
            # Extract key lines: count + first substantive bullet points
            lines = [l.strip() for l in content.split("\n") if l.strip() and not l.startswith("#")]
            top = [_compact_field(l.lstrip("- "), 80) for l in lines[:5]]
            return f"topic={_compact_field(topic, 60)}|papers={count}|highlights={'; '.join(top)}"

        def brief():
            # Structured bullets, no narrative
            lines = [f"{topic} ({count} papers)"]
            for line in content.split("\n"):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                lines.append(truncate(line, 120))
                if len(lines) > 15:
                    break
            return "\n".join(lines)

        def full():
            return f"# Topic: {topic} ({count} papers)\n\n{content}"

        return format_response(compact, brief, full, detail)

    @mcp.tool()
    async def synthesize_project(project: str = "khonliang", detail: str = "brief") -> str:
        """Project applicability brief. detail: compact|brief|full."""
        projects = pipeline.config.get("projects", {})
        if project not in projects:
            available = ", ".join(projects.keys()) or "none configured"
            return f"Project '{project}' not found. Available: {available}"

        cfg = projects[project]
        result = await synthesizer.project_brief(
            project, cfg.get("description", "")
        )
        if not result.success:
            return result.content

        content = result.content
        count = result.paper_count

        def compact():
            lines = [l.strip() for l in content.split("\n") if l.strip() and not l.startswith("#")]
            top = [_compact_field(l.lstrip("- "), 80) for l in lines[:5]]
            return f"project={_compact_field(project, 30)}|papers={count}|highlights={'; '.join(top)}"

        def brief():
            lines = [f"{project} ({count} papers)"]
            for line in content.split("\n"):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                lines.append(truncate(line, 120))
                if len(lines) > 15:
                    break
            return "\n".join(lines)

        def full():
            return f"# {project} Brief ({count} papers)\n\n{content}"

        return format_response(compact, brief, full, detail)

    @mcp.tool()
    async def synthesize_landscape(detail: str = "brief") -> str:
        """Research landscape overview. detail: compact|brief|full."""
        result = await synthesizer.landscape()
        if not result.success:
            return result.content

        content = result.content
        count = result.paper_count

        def compact():
            lines = [l.strip() for l in content.split("\n") if l.strip() and not l.startswith("#")]
            top = [_compact_field(l.lstrip("- "), 80) for l in lines[:5]]
            return f"scope=landscape|papers={count}|highlights={'; '.join(top)}"

        def brief():
            lines = [f"Landscape ({count} papers)"]
            for line in content.split("\n"):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                lines.append(truncate(line, 120))
                if len(lines) > 15:
                    break
            return "\n".join(lines)

        def full():
            return f"# Research Landscape ({count} papers)\n\n{content}"

        return format_response(compact, brief, full, detail)

    @mcp.tool()
    async def brief_on(
        topic: str,
        in_context_of: str = "",
        project: str = "",
        detail: str = "brief",
        top_k: int = 5,
    ) -> str:
        """Topic-in-context brief over the corpus.

        Single-shot alternative to synthesize_topic that (a) accepts an
        ``in_context_of`` scoping phrase and (b) expands recall via
        multi-query retrieval (topic / topic+context / context) and then
        bundles per-paper summaries under the detail-level budget.

        Retrieval is two-stage. Stage 1 is SQL FTS via
        ``pipeline.search`` with multi-query expansion. Stage 2, which
        fires only when the stage-1 union is smaller than ``top_k``,
        reuses the pipeline's existing Ollama embedder to rank a
        broader candidate pool by cosine similarity and merges hits
        above a confidence threshold. If the embedding pipeline is
        unavailable the call short-circuits cleanly and returns the
        stage-1 result unchanged.

        Does not spin up a new distillation pipeline — it reuses whatever
        summary ``distill_paper`` already produced for each selected
        entry, falling back to the entry's own content head if no
        summary is stored.

        Returns JSON:
          {brief, source_ids, retrieval_diagnostics: {queries_run,
           total_hits, top_k_chosen, per_query_hits,
           fts_hits, embedding_hits, union_size, embedding_short_circuit,
           source_by_id}}

        detail: compact (TL;DR + bare id list), brief (TL;DR + one-line
        per source, target <=2000 chars), full (per-source paragraph).
        """
        topic = (topic or "").strip()
        ctx = (in_context_of or "").strip()
        if not topic:
            return json.dumps({
                "brief": "brief_on requires a non-empty topic.",
                "source_ids": [],
                "retrieval_diagnostics": {
                    "queries_run": [],
                    "total_hits": 0,
                    "top_k_chosen": 0,
                    "per_query_hits": {},
                    "fts_hits": 0,
                    "embedding_hits": 0,
                    "union_size": 0,
                    "embedding_short_circuit": False,
                    "source_by_id": {},
                },
            })

        # 1. Multi-query expansion. Union + dedup by entry id; track which
        #    queries surfaced each entry so we can boost entries that
        #    appear in BOTH topic and context queries (per FR ranking
        #    guidance).
        queries: list[str] = [topic]
        if ctx:
            queries.append(f"{topic} {ctx}")
            queries.append(ctx)

        hits_per_query: dict[str, list[str]] = {}
        entries_by_id: dict[str, Any] = {}
        rank_reciprocal_sum: dict[str, float] = {}
        query_hit_counts: dict[str, int] = {}
        source_by_id: dict[str, str] = {}
        embedding_similarity_by_id: dict[str, float] = {}

        # Per-query fetch limit must be at least top_k so the final union
        # can plausibly fill the caller's requested size even when many
        # hits are shared across queries (and therefore deduped away).
        per_query_limit = max(10, int(top_k))

        threshold = pipeline.relevance.threshold if project else 0.0
        for q in queries:
            results = pipeline.search(q, limit=per_query_limit)
            if project:
                results = [
                    e for e in results
                    if (e.metadata or {}).get("relevance_scores", {})
                    .get(project, 0) >= threshold
                ]
            hits_per_query[q] = [e.id for e in results]
            for rank, entry in enumerate(results):
                entries_by_id.setdefault(entry.id, entry)
                rank_reciprocal_sum[entry.id] = (
                    rank_reciprocal_sum.get(entry.id, 0.0) + 1.0 / (rank + 1)
                )
                query_hit_counts[entry.id] = query_hit_counts.get(entry.id, 0) + 1
                source_by_id.setdefault(entry.id, "fts")

        fts_hits = len(entries_by_id)
        top_k = max(1, int(top_k))

        # 2. Optional second-stage embedding fallback. Fires only when
        #    stage 1 under-fills top_k. ``project`` scoping is stage-1
        #    only (out of scope per FR fr_researcher_c4df6fc5).
        embedding_hits_count = 0
        embedding_short_circuit = False
        if fts_hits < top_k and not project:
            from researcher.embedding_fallback import second_stage_embedding_hits

            hits, short_circuited = await second_stage_embedding_hits(
                pipeline,
                topic=topic,
                context=ctx,
                exclude_ids=entries_by_id.keys(),
                needed=top_k - fts_hits,
            )
            embedding_short_circuit = short_circuited
            for hit in hits:
                entry = hit.entry
                entries_by_id[entry.id] = entry
                source_by_id[entry.id] = "embedding"
                embedding_similarity_by_id[entry.id] = hit.similarity
                # Rank signals: embedding hits get query_hit_count=0 so
                # they always sort after FTS hits with any query match,
                # but among themselves they're ordered by similarity.
                query_hit_counts.setdefault(entry.id, 0)
                rank_reciprocal_sum[entry.id] = hit.similarity
                embedding_hits_count += 1

        total_hits = len(entries_by_id)

        if not entries_by_id:
            return json.dumps({
                "brief": (
                    f"No corpus matches for topic='{topic}'"
                    + (f" in_context_of='{ctx}'" if ctx else "")
                    + "."
                ),
                "source_ids": [],
                "retrieval_diagnostics": {
                    "queries_run": queries,
                    "total_hits": 0,
                    "top_k_chosen": 0,
                    "per_query_hits": {q: len(ids) for q, ids in hits_per_query.items()},
                    "fts_hits": 0,
                    "embedding_hits": 0,
                    "union_size": 0,
                    "embedding_short_circuit": embedding_short_circuit,
                    "source_by_id": {},
                },
            })

        # 3. Rank: (query_hit_count desc, reciprocal sum desc). Entries
        #    hit by both topic and context get strict preference; any
        #    FTS hit outranks every embedding-only hit (which has
        #    query_hit_count == 0).
        def _score(eid: str) -> tuple[int, float]:
            return (query_hit_counts[eid], rank_reciprocal_sum[eid])

        ranked_ids = sorted(entries_by_id.keys(), key=_score, reverse=True)
        chosen_ids = ranked_ids[:top_k]

        # 4. For each chosen entry, load its already-distilled summary if
        #    one exists — reusing distill_paper's output keeps the
        #    "10x-outlier survives unchanged" distill invariant intact.
        #    Fall back to the entry's own content head when no summary
        #    has been produced yet.
        per_source: list[dict[str, Any]] = []
        for eid in chosen_ids:
            entry = entries_by_id[eid]
            key_claim = ""
            summary_entry = pipeline.knowledge.get(f"{eid}_summary")
            if summary_entry is not None:
                try:
                    summary_data = json.loads(summary_entry.content)
                except (json.JSONDecodeError, TypeError):
                    summary_data = None
                if isinstance(summary_data, dict):
                    findings = summary_data.get("key_findings") or []
                    if findings and isinstance(findings[0], str):
                        key_claim = findings[0]
                    if not key_claim:
                        key_claim = summary_data.get("abstract", "") or ""
            if not key_claim:
                key_claim = (entry.content or "").strip().split("\n", 1)[0]
            # Store the full claim; renderers truncate for compact/brief and
            # emit the full text for detail='full'. Truncating at store time
            # would silently cap full() output at 220 chars.
            per_source.append({
                "id": eid,
                "title": entry.title,
                "key_claim_full": key_claim,
                "key_claim": truncate(key_claim, 220),
            })

        # 5. Bundle under the detail budget. No new LLM synth call —
        #    brief_on is intentionally a cheap retrieval+reuse primitive,
        #    distinct from synthesize_topic which does run a synth LLM.
        header = f"{topic}"
        if ctx:
            header += f" (context: {ctx})"
        header += f" - {len(chosen_ids)} of {total_hits} matching entries"

        def compact() -> str:
            ids = ",".join(chosen_ids)
            return f"topic={_compact_field(topic, 60)}|context={_compact_field(ctx, 60)}|ids={ids}"

        def brief() -> str:
            lines = [header]
            for s in per_source:
                line = f"[{s['id']}] {truncate(s['title'], 80)} - {s['key_claim']}"
                lines.append(truncate(line, 300))
            out = "\n".join(lines)
            if len(out) > 2000:
                out = out[:1997] + "..."
            return out

        def full() -> str:
            lines = [f"# {header}\n"]
            for s in per_source:
                lines.append(f"## [{s['id']}] {s['title']}")
                if s["key_claim_full"]:
                    lines.append(s["key_claim_full"])
                lines.append("")
            return "\n".join(lines)

        brief_text = format_response(compact, brief, full, detail)

        # Emit source_by_id only for entries actually in chosen_ids —
        # the diagnostic surfaces which rows fell to embedding fallback
        # without bloating into a full pool dump.
        chosen_sources = {eid: source_by_id.get(eid, "fts") for eid in chosen_ids}
        chosen_similarities = {
            eid: round(embedding_similarity_by_id[eid], 4)
            for eid in chosen_ids
            if eid in embedding_similarity_by_id
        }

        return json.dumps({
            "brief": brief_text,
            "source_ids": chosen_ids,
            "retrieval_diagnostics": {
                "queries_run": queries,
                "total_hits": total_hits,
                "top_k_chosen": len(chosen_ids),
                "per_query_hits": {q: len(ids) for q, ids in hits_per_query.items()},
                "fts_hits": fts_hits,
                "embedding_hits": embedding_hits_count,
                "union_size": total_hits,
                "embedding_short_circuit": embedding_short_circuit,
                "source_by_id": chosen_sources,
                "embedding_similarities": chosen_similarities,
            },
        })

    @mcp.tool()
    def project_capabilities(target: str = "") -> str:
        """Show what exists vs what's planned for each project.

        Automatically maintained as FRs move through their lifecycle.
        Synergize uses this to avoid proposing features that already exist.
        """
        caps = []
        for entry in pipeline.knowledge.get_by_tier(Tier.DERIVED):
            tags = entry.tags or []
            if "capability" not in tags:
                continue
            if target and f"cap:{target}" not in tags:
                continue
            caps.append(entry)

        if not caps:
            return "No capabilities tracked yet. Capabilities are recorded automatically when FRs are completed."

        # Group by target then status
        from collections import defaultdict
        grouped = defaultdict(lambda: defaultdict(list))
        for c in caps:
            t = (c.metadata or {}).get("target", "unknown")
            s = (c.metadata or {}).get("capability_status", "unknown")
            grouped[t][s].append(c.title)

        lines = ["# Project Capabilities\n"]
        for proj in sorted(grouped.keys()):
            lines.append(f"## {proj}")
            for status in ["exists", "planned", "exploring"]:
                items = grouped[proj].get(status, [])
                if items:
                    lines.append(f"\n### {status.upper()} ({len(items)})")
                    for item in items:
                        lines.append(f"- {item}")
            lines.append("")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Codebase scanning and repo registry
    # ------------------------------------------------------------------

    @mcp.tool()
    async def ingest_github(repo_url: str, label: str = "", depth: str = "readme+code") -> str:
        """Cleanroom ingest a GitHub repo: clone, AST-scan concepts, delete clone.

        No code is retained — only distilled capabilities and architecture patterns.
        depth: "readme" (README only), "readme+code" (AST scan), "full" (all docs)
        """
        result = await pipeline.ingest_github_repo(repo_url, label=label, depth=depth)
        if "error" in result:
            return result["error"]

        arch = result.get("architecture", "")
        header = f"{result['repo']} | {len(result['capabilities'])} capabilities | depth={result['depth']}"
        if arch:
            header += f" | {arch}"
        lines = [header]
        for cap in result.get("code_capabilities", []):
            lines.append(f"  [code] {cap}")
        for claim in result.get("readme_only_claims", []):
            lines.append(f"  [readme] {claim}")
        if result.get("imports_from"):
            for dep, items in result["imports_from"].items():
                lines.append(f"  imports {dep}: {', '.join(items[:3])}")
        if result.get("relevance_scores"):
            for proj, score in sorted(result["relevance_scores"].items(), key=lambda x: -x[1]):
                lines.append(f"  relevance({proj}): {score:.2f}")
        return "\n".join(lines)

    @mcp.tool()
    async def scan_codebase(project: str) -> str:
        """Scan a project's codebase to discover and store capabilities.

        Reads the repo, extracts code signatures, uses LLM to identify
        implemented features. Stores results as capability entries.
        """
        result = await pipeline.scan_codebase(project)
        if "error" in result:
            return f"Error: {result['error']}\n{result.get('raw', '')}"

        caps = result.get("capabilities", [])
        imports = result.get("imports_from", {})
        stored = result.get("stored", 0)

        lines = [f"{project}: {len(caps)} capabilities found, {stored} new stored"]
        for c in caps:
            lines.append(f"  {c}")
        if imports:
            for dep, usages in imports.items():
                lines.append(f"  imports from {dep}: {', '.join(usages)}")

        return "\n".join(lines)

    @mcp.tool()
    def register_repo(
        project: str,
        repo_path: str,
        description: str = "",
        depends_on: str = "",
        scope: str = "",
        owned_locally: bool | None = None,
        upstream_url: str = "",
        license_name: str = "",
    ) -> str:
        """Register or update a project repo in the DB.

        Stores repo location, description, scope, and dependencies
        so scan_codebase and synergize can find it.
        """
        deps = [d.strip() for d in depends_on.split(",") if d.strip()]
        pipeline.register_evidence_source(
            project,
            repo_path,
            description=description,
            depends_on=deps,
            scope=scope,
            owned_locally=owned_locally,
            upstream_url=upstream_url,
            license_name=license_name,
        )
        owned_text = (
            "owned_locally=auto"
            if owned_locally is None
            else f"owned_locally={bool(owned_locally)}"
        )
        return f"Registered {project} at {repo_path} ({owned_text})"

    @mcp.tool()
    def list_repos(owned_locally: str = "") -> str:
        """List all registered project repos."""
        filter_value = None
        if owned_locally.strip():
            normalized = owned_locally.strip().lower()
            if normalized in {"true", "1", "yes", "owned"}:
                filter_value = True
            elif normalized in {"false", "0", "no", "external"}:
                filter_value = False
        repos = []
        for item in pipeline.list_evidence_sources(filter_value):
            deps = ", ".join(item.get("depends_on", [])) or "none"
            repos.append(
                f"{item.get('project','?')} | {item.get('repo_path','?')} | "
                f"scope:{item.get('scope','?')} | deps:{deps} | "
                f"owned_locally:{item.get('owned_locally', False)}"
            )

        return "\n".join(repos) if repos else "No repos registered."

    @mcp.tool()
    def register_evidence_source(
        project: str,
        repo_path: str,
        description: str = "",
        depends_on: str = "",
        scope: str = "",
        owned_locally: bool | None = None,
        upstream_url: str = "",
        license_name: str = "",
    ) -> str:
        """Alias for register_repo with evidence-source terminology."""
        return register_repo(
            project=project,
            repo_path=repo_path,
            description=description,
            depends_on=depends_on,
            scope=scope,
            owned_locally=owned_locally,
            upstream_url=upstream_url,
            license_name=license_name,
        )

    @mcp.tool()
    def list_evidence_sources(owned_locally: str = "") -> str:
        """Alias for list_repos with evidence-source terminology."""
        return list_repos(owned_locally=owned_locally)

    @mcp.tool()
    def scan_cross_repo_integration(
        repos: str = "",
        threshold: float = 0.4,
        max_findings: int = 50,
        already_filed: str = "",
        dismissed: str = "",
        corpus_floor: float = 0.3,
        detail: str = "brief",
    ) -> str:
        """Cross-repo integration-opportunity scan. detail: compact|brief|full.

        Classifies integration candidates across >=2 registered repos into
        THREE signal classes and returns a REPORT — nothing is filed/promoted
        (developer intake is a separate reviewed step):
          - duplication    : >=2 repos implement the same concept -> shared-lib
          - complementarity : repo A implements what repo B lists as a gap
          - latent-concept  : a corpus concept no repo uses but both should

        Generic infra concepts (HTTP, logging, config, serialization) are
        filtered as noise. Findings carry provenance (repos, concepts, corpus
        sources). ``repos`` is a comma-separated project list; empty scans all
        registered repos. ``threshold`` gates repo IMPLEMENTATION; latent
        concepts use the independent ``corpus_floor`` (min triple confidence),
        so raising ``threshold`` doesn't drop otherwise-valid latent findings.

        DEDUP: pass ``already_filed`` / ``dismissed`` as JSON arrays of
        ``{concept, signal_class?, repos?}`` (or ``{dedup_key}``) — matching
        candidates are suppressed so repeated runs don't re-surface the same
        idea. Researcher has no outbound path to developer's FR store, so the
        CALLER (e.g. developer, which reads its own FRs) supplies these; when
        omitted the report flags that findings were not deduped this run.
        """
        from researcher.util import split_csv

        def _parse_dedup(value: str, label: str):
            if not value.strip():
                return None
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                return f"cross-repo scan: {label} must be a JSON array"
            if not isinstance(parsed, list):
                return f"cross-repo scan: {label} must be a JSON array"
            return parsed

        filed = _parse_dedup(already_filed, "already_filed")
        if isinstance(filed, str):
            return filed
        dropped = _parse_dedup(dismissed, "dismissed")
        if isinstance(dropped, str):
            return dropped

        repo_list = split_csv(repos) or None
        report = pipeline.scan_cross_repo_integration(
            repos=repo_list,
            threshold=threshold,
            max_findings=max_findings,
            already_filed=filed,
            dismissed=dropped,
            corpus_floor=corpus_floor,
        )

        if report.get("error"):
            return f"cross-repo scan: {report['error']}"

        findings = report["findings"]
        by_class = report["by_class"]
        repos_scanned = report["repos"]

        def _class_line():
            return " ".join(
                f"{k}:{v}" for k, v in by_class.items() if v
            ) or "none"

        def compact():
            lines = [
                f"repos={','.join(repos_scanned)}|findings={report['finding_count']}|{_class_line()}|auto_filed=false"
            ]
            for f in findings[:15]:
                lines.append(
                    f"{f['signal_class']}|{_compact_field(f['concept'], 40)}|{','.join(f['repos'])}"
                )
            return "\n".join(lines)

        def brief():
            lines = [
                f"Cross-repo scan: {report['finding_count']} candidates across "
                f"{len(repos_scanned)} repos ({_class_line()}). Nothing filed."
            ]
            if report.get("dedup_gap"):
                lines.append(f"note: {report['dedup_gap']}")
            for f in findings:
                lines.append(
                    f"[{f['signal_class']}] {f['concept']} — {', '.join(f['repos'])}"
                )
            return "\n".join(lines)

        def full():
            lines = [
                f"# Cross-repo integration scan ({report['finding_count']} candidates)",
                f"repos: {', '.join(repos_scanned)}",
                f"classes: {_class_line()} | auto_filed: false",
            ]
            if report.get("dedup_gap"):
                lines.append(f"dedup gap: {report['dedup_gap']}")
            lines.append("")
            for f in findings:
                lines.append(f"## [{f['signal_class']}] {f['concept']} (score {f['score']})")
                lines.append(f"- repos: {', '.join(f['repos'])}")
                lines.append(f"- {f['summary']}")
                if f.get("corpus_sources"):
                    lines.append(f"- corpus sources: {', '.join(f['corpus_sources'])}")
                lines.append("")
            return "\n".join(lines)

        return format_response(compact, brief, full, detail)

    # ------------------------------------------------------------------
    # RR-8: Per-Project Landscape Reports
    # ------------------------------------------------------------------

    @mcp.tool()
    async def project_landscape(project: str, detail: str = "brief") -> str:
        """Research landscape for a specific project. Shows relevant concepts,
        paper counts, and capabilities. detail='brief' or 'full'."""
        projects = pipeline.config.get("projects", {})
        if project not in projects:
            return f"Unknown project. Available: {', '.join(projects.keys())}"

        from khonliang_researcher import build_project_scores

        # Concepts scored for this project
        scores = build_project_scores(pipeline.knowledge, pipeline.triples)
        proj_concepts = {
            c: s[project] for c, s in scores.items()
            if project in s and s[project] >= 0.4
        }
        top_concepts = sorted(proj_concepts.items(), key=lambda x: -x[1])

        # Paper counts
        distilled = len(pipeline.knowledge.get_by_status(EntryStatus.DISTILLED, tier=Tier.IMPORTED))
        total = len(list(pipeline.knowledge.get_by_tier(Tier.IMPORTED)))

        # Capabilities
        caps_exist = []
        caps_planned = []
        for entry in pipeline.knowledge.get_by_tier(Tier.DERIVED):
            tags = entry.tags or []
            if "capability" not in tags or f"cap:{project}" not in tags:
                continue
            status = (entry.metadata or {}).get("capability_status", "")
            if status == "exists":
                caps_exist.append(entry.title)
            elif status == "planned":
                caps_planned.append(entry.title)

        def brief():
            lines = [f"{project} | concepts:{len(proj_concepts)} papers:{distilled}/{total} exists:{len(caps_exist)} planned:{len(caps_planned)}"]
            if top_concepts:
                lines.append("top concepts: " + ", ".join(f"{c}({s:.0%})" for c, s in top_concepts[:8]))
            return "\n".join(lines)

        def full():
            lines = [f"{project} landscape"]
            lines.append(f"papers: {distilled} distilled / {total} total")
            lines.append(f"concepts ({len(proj_concepts)}):")
            for c, s in top_concepts[:15]:
                lines.append(f"  {c} ({s:.0%})")
            if caps_exist:
                lines.append(f"exists ({len(caps_exist)}):")
                for c in caps_exist:
                    lines.append(f"  {c}")
            if caps_planned:
                lines.append(f"planned ({len(caps_planned)}):")
                for c in caps_planned:
                    lines.append(f"  {c}")
            return "\n".join(lines)

        return brief_or_full(brief, full, detail=detail)

    # ------------------------------------------------------------------
    # RR-10: Environment Health Checks
    # ------------------------------------------------------------------

    @mcp.tool()
    async def health_check() -> str:
        """Check Ollama version, model availability, and system health."""
        import subprocess
        import shutil

        lines = []

        # Ollama version
        try:
            result = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=5)
            version = result.stdout.strip().replace("ollama version is ", "")
            lines.append(f"ollama: {version}")
        except Exception as e:
            lines.append(f"ollama: ERROR ({e})")

        # Check required models
        models_config = pipeline.config.get("models", {})
        try:
            result = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=10)
            installed = {line.split()[0].split(":")[0] for line in result.stdout.strip().split("\n")[1:] if line.strip()}
            checks = []
            for role, value in models_config.items():
                if isinstance(value, str):
                    checks.append((role, value))
                elif isinstance(value, list):  # summarizer_tiers: [{model: ...}, ...]
                    checks.extend(
                        (f"{role}[{i}]", tier["model"])
                        for i, tier in enumerate(value)
                        if isinstance(tier, dict) and isinstance(tier.get("model"), str)
                    )
            for role, model in checks:
                model_base = model.split(":")[0]
                status = "ok" if model_base in installed else "MISSING"
                lines.append(f"  {role}: {model} [{status}]")
        except Exception as e:
            lines.append(f"  models: ERROR ({e})")

        # DB size
        from pathlib import Path
        db_path = pipeline.config.get("db_path", "data/researcher.db")
        if Path(db_path).exists():
            size_mb = Path(db_path).stat().st_size / (1024 * 1024)
            lines.append(f"db: {size_mb:.1f}MB")

        # Disk space
        disk = shutil.disk_usage("/")
        free_gb = disk.free / (1024**3)
        lines.append(f"disk: {free_gb:.1f}GB free")

        # Paper stats
        distilled = len(pipeline.knowledge.get_by_status(EntryStatus.DISTILLED, tier=Tier.IMPORTED))
        q = pipeline.distill_queue_counts()
        lines.append(
            f"papers: {distilled} distilled, {q['pending']} pending, "
            f"{q['retrying']} retrying, {q['failed']} failed"
        )

        return "\n".join(lines)

    # Wrap the built-in MCP readers as well as the researcher-specific ones.
    # The tool metadata/signatures are unchanged; only the input view changes.
    corpus_tools = {
        "knowledge_search", "knowledge_context", "triple_query", "triple_context",
        "fetch_paper", "strike_paper", "distill_paper", "distill_pending", "find_relevant", "reading_list",
        "paper_context", "paper_digest", "score_relevance", "ingest_idea", "research_idea",
        "research_capabilities", "consume_research_request",
        "link_paper_to_idea", "brief_idea", "concept_matrix", "concept_tree", "concept_index",
        "concept_expand", "concept_path", "concept_taxonomy", "investigation_workspace", "get_passage",
        "concepts_for_project", "concept_map_freshness", "synergize_concepts", "synergize",
        "synergize_compare", "evaluate_capability", "synthesize_topic", "synthesize_project",
        "synthesize_landscape", "brief_on", "project_capabilities", "project_landscape",
    }
    for name in corpus_tools:
        tool = mcp._tool_manager.get_tool(name)
        if tool is not None:
            tool.fn = visibility.wrap(tool.fn)
            tool.is_async = True
    return mcp


def main():
    parser = argparse.ArgumentParser(description="khonliang-researcher MCP server")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    parser.add_argument("--db", help="Override database path")
    parser.add_argument("--transport", default="stdio", choices=["stdio"])
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )

    # Override db_path if provided
    import yaml
    config_path = Path(args.config)
    if args.db and config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f) or {}
        config["db_path"] = args.db
        # Write temp config (or just pass directly)

    pipeline = create_pipeline(args.config)
    mcp = create_research_server(pipeline)
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
