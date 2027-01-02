"""Research pipeline: fetch → ingest → distill → extract triples.

Orchestrates khonliang components:
  - ResearchPool for threaded fetch/parse
  - KnowledgeStore for paper storage (Tier 2 raw, Tier 3 summaries)
  - TripleStore for relationship extraction
  - DigestStore for activity tracking
  - Roles for LLM distillation
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

import yaml

from khonliang.knowledge.passages import PassageStore
from khonliang.knowledge.store import KnowledgeStore, KnowledgeEntry, Tier, EntryStatus
from khonliang.knowledge.triples import TripleStore, normalize_predicate
from khonliang.digest.store import DigestStore
from khonliang.pool import ModelPool
from khonliang.research.pool import ResearchPool
from khonliang.research.models import ResearchTask

from researcher.dispatch import dispatch_localities
from researcher.fetcher import (
    FetchBlockedError,
    FetchResult,
    extract_arxiv_id,
    fetch_url,
    is_http_url,
    safe_url_ref,
)
from researcher.ingest_watcher import IngestWatcherStore
from researcher.ocr import OCR, fetch_options
from researcher.open_access import (
    OpenCopy,
    extract_doi,
    arxiv_id_from_doi,
    extract_page_identifiers,
    ieee_article_number,
    ieee_doi,
    lookup_by_title,
    resolve_open_copy,
    title_key,
)
from researcher.sources import (
    ARXIV as ARXIV_SOURCE,
    SourceMatch,
    disabled_adapters,
    match_source,
)
from researcher.parser import parse_paper_list, PaperReference
from researcher.queue import PaperFetcher, ListParser
from researcher.idea import IdeaParserRole
from researcher.relevance import RelevanceScorer
from researcher.roles import (
    SummarizerRole, SectionSummarizerRole, ExtractorRole, AssessorRole, parse_model_num_ctx,
    parse_summarizer_models,
)
from researcher.batches import BatchStore
from researcher.distill_lock import DistillLockStore
from researcher.search_engines import search_papers
from researcher.self_catalog import build_self_catalog, idea_index_record, paper_index_record
from researcher.structure import StructureRole

logger = logging.getLogger(__name__)

# Substrings of sqlite3.OperationalError messages that indicate a transient
# DB-unavailable condition, as opposed to a persistent bug (missing
# table/column, malformed SQL, a corrupt file) — sqlite3.OperationalError is
# raised for BOTH categories, so catching the exception TYPE alone (codex P1
# round 1, bug 706df96b) would still swallow a real programming error into
# the retryable ``errored`` path forever. There's no finer-grained exception
# type to distinguish these, so this matches on message text instead —
# deliberately a SHORT, conservative list, not every plausibly-transient
# SQLite message. Two categories only:
#   - "unable to open database file": the literal error this bug hit (a
#     wedged/duplicate agent process contending for the file) — direct
#     operational evidence this one is transient here. Trustworthy as
#     transient-in-practice (not just "usually"): ``create_pipeline()`` now
#     validates ``db_path`` is actually openable at boot (a real
#     open-then-close connection, not just an ``os.access`` check) and
#     raises loudly if it isn't (codex round 6, bug 706df96b) — so a
#     misconfigured path (bad path, missing directory, broken permissions)
#     fails immediately at process startup instead of ever reaching this
#     message mid-``distill()``. Any occurrence of this message here,
#     after boot, is therefore a real runtime hiccup on a path already
#     proven to work, not a masked misconfiguration.
#   - "database is locked" / "database is busy" / "database table is locked"
#     / "database schema is locked": SQLite's own lock-contention messages,
#     transient BY DEFINITION (another connection holds the relevant lock
#     right now; it always clears once that connection finishes — codex P1
#     round 4 added the table/schema-lock variants alongside the
#     whole-database one, same category).
# Deliberately EXCLUDED (codex P1 round 3): "disk I/O error" and "attempt to
# write a readonly database" — both can just as easily indicate a permanent
# environment regression (failing disk, a misconfigured permission/mount)
# as a transient blip, and misclassifying persistent-as-transient means the
# entry silently retries forever instead of surfacing the outage — a worse
# failure mode than the loud crash this whole guard exists to soften. When
# in doubt, raise loudly; only whitelist messages that are EITHER a known
# lock-contention message (transient by SQLite's own definition) OR have a
# concrete, known-here transient cause (the file-open error this bug hit).
_TRANSIENT_SQLITE_MESSAGES = (
    "unable to open database file",
    "database is locked",
    "database is busy",
    "database table is locked",
    "database schema is locked",
)


def _is_transient_sqlite_error(exc: sqlite3.OperationalError) -> bool:
    """True iff ``exc`` looks like a transient DB-unavailable condition
    rather than a persistent schema/query bug (codex P1 round 2, 706df96b)."""
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_SQLITE_MESSAGES)


@dataclass
class DistillResult:
    entry_id: str
    title: str
    summary: Optional[Dict[str, Any]] = None
    triples: List[Dict[str, Any]] = field(default_factory=list)
    assessments: Dict[str, Any] = field(default_factory=dict)
    # Set when the paper was summarized as a tree (researcher/summary_tree.py):
    # ``summary_tree`` goes to the summary entry's metadata and
    # ``passage_summaries`` onto the paper's passages.
    summary_tree: Optional[Dict[str, Any]] = None
    passage_summaries: Dict[str, str] = field(default_factory=dict)
    # Why a long paper fell back to one summarizer call (truncated, no
    # passage citations), stored on the summary so such papers can be found.
    summary_fallback: Optional[str] = None
    success: bool = False
    # True when distill was a no-op because a live owner already holds the lock
    # — a skip, NOT a failure (must not count against a worker's retry budget).
    skipped: bool = False
    # True when a DB error hit the pre-LLM window (entry lookup / lock claim /
    # PROCESSING flip) — a transient infra failure, NOT a content failure.
    # Distinct from ``skipped`` (another live owner) and from an ordinary
    # ``success=False`` (LLM/content failure, entry marked FAILED): the entry's
    # status is left untouched (usually still INGESTED) so the embedded worker
    # retries it on its next scan without spending a distill_retry attempt
    # (bug_khonliang-researcher_706df96b).
    errored: bool = False
    # True when the distill lock itself could not be released (release()
    # exhausted its transient-failure retries) — the lock row is still held
    # by this (still-live) process, so the entry will be skipped by every
    # live-lock check until this process restarts. Usually accompanies
    # ``errored=True`` (the PROCESSING-flip failure path), but can also occur
    # on an otherwise-successful distill if only the final release fails —
    # ``success``/``errored`` describe whether distillation itself worked;
    # ``stuck`` is an orthogonal signal about lock hygiene, so a caller/
    # monitor can tell "will retry soon" from "needs a process restart to
    # recover" (codex P2 round 5, 706df96b).
    stuck: bool = False
    error: Optional[str] = None
    not_found: bool = False


def is_paper_entry(entry: KnowledgeEntry) -> bool:
    """Return True iff ``entry`` is a URL-backed paper (not an idea or other non-paper import).

    Papers are ingested via :meth:`ResearchPipeline.ingest_paper` with ``tags=["paper"]``
    and a non-empty ``metadata["url"]``. Ideas (``tags=["idea"]``) and other Tier.IMPORTED
    entries have no URL and should be excluded from ingest-watcher snapshots and
    librarian classification loops.
    """
    if "paper" not in (entry.tags or []):
        return False
    meta = entry.metadata or {}
    url = str(meta.get("url", "") or "").strip()
    return bool(url)


def update_capability_status(
    knowledge: KnowledgeStore,
    target: str,
    title: str,
    concept: str,
    status: str,
    fr_id: str = "",
):
    """Track what exists/is planned per project. Call on FR status changes.

    Status is monotonic: 'exists' is never downgraded to 'planned'.
    Tags and content are kept in sync with the resolved status.
    """
    def _resolve(current: str, new: str) -> str:
        if current == "exists" or new == "exists":
            return "exists"
        return new

    cap_id = f"cap_{target}_{hashlib.sha256(title.encode()).hexdigest()[:8]}"

    existing = knowledge.get(cap_id)
    if existing:
        metadata = existing.metadata or {}
        resolved = _resolve(metadata.get("capability_status", ""), status)
        metadata["target"] = target
        metadata["concept"] = concept
        metadata["capability_status"] = resolved
        metadata.setdefault("sensitivity", "public")
        if fr_id:
            metadata["fr_id"] = fr_id
        existing.metadata = metadata
        existing.content = f"{resolved}: {title}"
        existing.tags = [
            t for t in (existing.tags or [])
            if not t.startswith("cap:") and t != "capability"
        ] + ["capability", f"cap:{target}", f"cap:{resolved}"]
        knowledge.add(existing)
    else:
        entry = KnowledgeEntry(
            id=cap_id,
            tier=Tier.DERIVED,
            title=title,
            content=f"{status}: {title}",
            source="capability_tracker",
            scope="capability",
            tags=["capability", f"cap:{target}", f"cap:{status}"],
            status=EntryStatus.DISTILLED,
            metadata={
                "target": target,
                "concept": concept,
                "capability_status": status,
                "fr_id": fr_id,
                "sensitivity": "public",
            },
        )
        knowledge.add(entry)


def _readability_fallback_cfg(config) -> "Dict[str, Any] | None":
    """Pull ``fetcher.readability_fallback`` from a possibly-absent/malformed
    config. Returns ``None`` (fail-closed) for a missing config, a missing or
    non-dict ``fetcher`` block (e.g. ``fetcher: null`` or a bare string in user
    YAML), so neither pipeline init nor ingest_paper raises on bad config.
    """
    if not isinstance(config, dict):
        return None
    fetcher_cfg = config.get("fetcher")
    if not isinstance(fetcher_cfg, dict):
        return None
    return fetcher_cfg.get("readability_fallback")


def _fetcher_cfg(config) -> Dict[str, Any]:
    """The ``fetcher`` block of a possibly-absent/malformed config, or ``{}``."""
    fetcher_cfg = config.get("fetcher") if isinstance(config, dict) else None
    return fetcher_cfg if isinstance(fetcher_cfg, dict) else {}


def _open_access_cfg(config) -> "Dict[str, Any] | None":
    """``fetcher.open_access`` from a possibly-absent/malformed config."""
    return _fetcher_cfg(config).get("open_access")


def _has_paper_ids(metadata: Dict[str, Any], url: str) -> bool:
    """Whether an entry carries an arXiv ID or DOI of its own. IDs found by
    looking its title up (``ids_via: title_lookup``) don't count: they came
    from the title, so they can't tell two same-titled papers apart."""
    if extract_arxiv_id(url or ""):
        return True
    if metadata.get("ids_via") == "title_lookup":
        return False
    return bool(metadata.get("arxiv_id") or metadata.get("doi"))


def _paper_title_keys(
    metadata: Dict[str, Any], title: "str | None", has_ids: bool,
) -> "tuple[Optional[str], List[str]]":
    """``(own_key, match_keys)``: the URL-index key an entry's title is stored
    under, and the keys a new entry with this title may match. ``(None, [])``
    when the title doesn't identify a paper.

    Only titles that identify a paper count: one the page declares in
    ``citation_title``, or the title of an arXiv or DOI entry. A plain web
    page's ``<title>`` doesn't, so two blog posts with the same headline are
    not merged.

    A title only links an entry without an arXiv ID or DOI to another entry
    (a USENIX landing page to its arXiv copy, or the reverse). Two entries that
    both have identifiers are distinct papers when those differ, however alike
    their titles ("Large Language Models: A Survey"), so entries with
    identifiers are keyed ``title:`` and only match ``title-noid:`` keys.
    """
    candidate = metadata.get("citation_title") or (title if has_ids else None)
    key = title_key(candidate)
    if not key:
        return None, []
    if has_ids:
        return f"title:{key}", [f"title-noid:{key}"]
    return f"title-noid:{key}", [f"title:{key}", f"title-noid:{key}"]


def _adapter_disabled(config, name: str) -> bool:
    return name in disabled_adapters(_fetcher_cfg(config).get("adapters"))


# A landing page shorter than this is treated as abstract-only when it
# declares a citation_pdf_url. Abstract pages with navigation and citation
# exports reach ~2,000 words (ACL Anthology); full-text HTML runs far longer.
_LANDING_PAGE_MAX_WORDS = 3000


_IDEA_TITLE_MAX_CHARS = 120

# Cap on the body text fed to the triple extractor for ideas/blogs. The
# extractor is prompt-tuned for paper *summaries*, not full articles, and has
# no input-length guard; a full RSS/web post can overflow the model context and
# degrade to ``success=False`` (0 triples) on exactly the large posts the
# feature targets. Extracting from the lead section keeps it bounded and
# reliable (Codex review on bug_khonliang-researcher_4acd9bbd).
_IDEA_EXTRACT_MAX_CHARS = 8000


def derive_idea_title(text: str, parsed_title: object = "") -> str:
    """Best-effort human-readable title for an ingested idea / blog.

    The idea-parser often returns no usable title for a full blog post
    (it's tuned for short informal notes), so ``ingest_idea`` used to fall
    straight back to the literal string ``"Untitled idea"``
    (bug_khonliang-researcher_4acd9bbd). Backfill from the source instead:

    1. the parser's title, when it's a real non-empty string (not the
       ``"Untitled idea"`` sentinel);
    2. an explicit ``title:`` field in YAML/TOML front matter, when the body
       is a static-site-generator export (Jekyll/Hugo etc.);
    3. the first Markdown/Setext heading or first non-empty line of the
       body (after any front matter), stripped of ``#``/list/quote markers;
    4. ``"Untitled idea"`` when nothing is derivable.

    The result is whitespace-collapsed and capped at
    ``_IDEA_TITLE_MAX_CHARS`` on a word boundary. The ``source_label`` is
    deliberately NOT consulted here — ``ingest_idea`` owns the ``(label)``
    suffix and falls back to the bare label itself, so passing it in would
    double it (``"feed (feed)"``).
    """
    def _clean(line: str) -> str:
        # Strip leading Markdown heading (#), blockquote (>) and bullet-list
        # (-, *, +) markers, then collapse internal whitespace. Numbered
        # prefixes (``1.``/``2)``) are deliberately NOT stripped — a title like
        # "2024. A year in review" or "1) Why this matters" is a real title, not
        # a list item, and mangling it is worse than leaving an actual list
        # number in place (Codex review on bug_khonliang-researcher_4acd9bbd).
        stripped = re.sub(r"^\s*(#{1,6}\s+|>\s+|[-*+]\s+)+", "", line)
        return re.sub(r"\s+", " ", stripped).strip()

    if isinstance(parsed_title, str):
        candidate = parsed_title.strip()
        if candidate and candidate.lower() != "untitled idea":
            return _cap_title(candidate)

    if isinstance(text, str):
        lines = text.splitlines()
        # Skip a leading YAML (---) / TOML (+++) front-matter block, but mine
        # it for an explicit ``title:`` / ``title =`` first — SSG exports put
        # the real title there, and the first body line is the "---" fence
        # otherwise (Codex review on bug_khonliang-researcher_4acd9bbd).
        first = next((i for i, l in enumerate(lines) if l.strip()), None)
        body_start = 0
        if first is not None and lines[first].strip() in ("---", "+++"):
            fence = lines[first].strip()
            # Skip at least the opening fence so an unclosed block doesn't make
            # the bare "---" the title; advance past the closing fence if found.
            body_start = first + 1
            for j in range(first + 1, len(lines)):
                if lines[j].strip() == fence:
                    body_start = j + 1
                    break
                m = re.match(r"\s*title\s*[:=]\s*(.+)", lines[j])
                if m:
                    val = m.group(1).strip().strip("'\"").strip()
                    if val:
                        return _cap_title(val)
        for raw in lines[body_start:]:
            cleaned = _clean(raw)
            if cleaned:
                return _cap_title(cleaned)

    return "Untitled idea"


def _cap_title(title: str) -> str:
    """Collapse whitespace and cap at ``_IDEA_TITLE_MAX_CHARS`` (word-aware)."""
    title = re.sub(r"\s+", " ", title).strip()
    if len(title) <= _IDEA_TITLE_MAX_CHARS:
        return title
    cut = title[:_IDEA_TITLE_MAX_CHARS].rsplit(" ", 1)[0].rstrip()
    return (cut or title[:_IDEA_TITLE_MAX_CHARS].rstrip()) + "…"


# Minimum members an enumerated capability family must have before it is
# rolled up into a single entry (FR 97eb7550, dog_36ae942f: a README's 24
# "Language Support for <lang>" claims should collapse to one capability so
# they don't dilute find_relevant scoring).
_CAP_FAMILY_MIN = 3


def collapse_capability_families(
    capabilities: list, min_family: int = _CAP_FAMILY_MIN
) -> list:
    """Roll up enumerated capability families that differ only by a trailing token.

    README capability extraction frequently emits one entry per enumerated
    value — e.g. ``"Language Support for English"``, ``"Language Support for
    French"`` … 24 times — which are noise, not distinct features. Capabilities
    are grouped by a shared ``"<stem> for <variant>"`` enumerator when present
    (so multi-word variants like ``"Traditional Chinese"`` stay intact),
    otherwise by everything-but-the-final-token. Any group of ``>= min_family``
    members collapses to a single ``"<prefix> (N variants: a, b, …)"`` entry at
    the position of the family's first member. Order and all non-family
    capabilities are preserved unchanged.
    """
    def _split(cap: str):
        """Return ``(group_key, prefix, variant)`` or ``None`` if too short to
        ever form a family. Prefers the ``" for "`` enumerator connector so
        multi-word variants are not split mid-phrase."""
        s = str(cap).strip()
        pos = s.lower().rfind(" for ")
        if 0 < pos < len(s) - 5:
            prefix = s[: pos + 4]            # "<stem> for"
            variant = s[pos + 5:].strip()
            if prefix and variant:
                return prefix.lower(), prefix, variant
        words = s.split()
        # Need at least a 2-word prefix + a trailing token to form a family;
        # single/two-word capabilities are never collapsed.
        if len(words) < 3:
            return None
        return " ".join(words[:-1]).lower(), " ".join(words[:-1]), words[-1]

    # group_key -> list of (orig_index, prefix, variant); ungroupable caps keyed
    # uniquely so they always pass through in place.
    groups: "Dict[str, list]" = {}
    for idx, cap in enumerate(capabilities):
        parsed = _split(cap)
        if parsed is None:
            groups[f"\0{idx}"] = [(idx, str(cap), None)]
            continue
        key, prefix, variant = parsed
        groups.setdefault(key, []).append((idx, prefix, variant))

    emitted_at: "Dict[int, object]" = {}
    for key, members in groups.items():
        if len(members) >= min_family and not key.startswith("\0"):
            first_idx, prefix, _ = members[0]
            variants = [v for _, _, v in members]
            shown = ", ".join(variants[:6]) + ("…" if len(variants) > 6 else "")
            emitted_at[first_idx] = f"{prefix} ({len(members)} variants: {shown})"
        else:
            for idx, _, _ in members:
                emitted_at[idx] = capabilities[idx]

    return [emitted_at[idx] for idx in range(len(capabilities)) if idx in emitted_at]


class ResearchPipeline:
    """Main orchestrator for the research paper pipeline."""

    def __init__(
        self,
        knowledge: KnowledgeStore,
        triples: TripleStore,
        digest: DigestStore,
        pool: ModelPool,
        config: Optional[Dict[str, Any]] = None,
        *,
        caller: Optional[str] = None,
    ):
        self.knowledge = knowledge
        self.triples = triples
        self.digest = digest
        self.pool = pool
        self.config = config or {}
        self.ocr = OCR.from_config(self.config, caller=caller)
        self.event_publisher: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None
        # Per-paper distill ownership locks, in the shared knowledge DB so all
        # drainers (embedded worker + on-demand start_distillation + standalone
        # worker) coordinate cross-process (bug abfe679b).
        self.locks = DistillLockStore(knowledge.db_path)
        # Durable re-run batches (fr_khonliang-researcher_fa5a63c8), drained by
        # the distill worker when its ingest queue is empty.
        self.batches = BatchStore(knowledge.db_path, self.locks.owner, self.locks.owner_alive)

        # Domain rules — injected into LLM prompts for domain-specific evaluation.
        # Generic researcher has no rules; domain researchers add them via config.
        # Defensive: `domain:` may be null or malformed in user-written YAML.
        domain_cfg = self.config.get("domain") or {}
        if not isinstance(domain_cfg, dict):
            domain_cfg = {}
        raw_rules = domain_cfg.get("rules") or []
        if isinstance(raw_rules, str):
            raw_rules = [raw_rules]
        elif not isinstance(raw_rules, list):
            raw_rules = []
        domain_rules_list = [str(r).strip() for r in raw_rules if str(r).strip()]
        if domain_rules_list:
            domain_name = domain_cfg.get("name") or "domain"
            domain_rules_text = f"Domain rules ({domain_name}):\n" + "\n".join(
                f"- {r}" for r in domain_rules_list
            )
        else:
            domain_rules_text = None

        # LLM roles (with optional domain rule injection)
        self.summarizer = SummarizerRole(
            pool, domain_rules=domain_rules_text, models=self.config.get("models"),
        )
        self.section_summarizer = SectionSummarizerRole(pool, domain_rules=domain_rules_text)
        self.extractor = ExtractorRole(pool, domain_rules=domain_rules_text)
        self.assessor = AssessorRole(pool, domain_rules=domain_rules_text)
        self.idea_parser = IdeaParserRole(pool)
        # structure(): schema-constrained extraction, distill's typed
        # sibling (fr_researcher_d813ad52). Hot tier defaults to the
        # "structure" pool role (falls back to summarizer's model when
        # unconfigured — see create_pipeline); escalation reuses the
        # existing "reviewer" tier rather than adding a second config key.
        self.structure = StructureRole(pool)

        # Persistent blackboard for relevance signal learning
        from khonliang.gateway.blackboard import Blackboard
        db_dir = Path(self.config.get("db_path", "data/researcher.db")).parent
        self.blackboard = Blackboard(persist_to=str(db_dir / "blackboard.db"))

        # Relevance scorer (lazy init on first use)
        self.relevance = RelevanceScorer(
            targets=self.config.get("projects", {}),
            ollama_url=self.config.get("ollama_url", "http://localhost:11434"),
            model=self.config.get("models", {}).get("embedder", "nomic-embed-text"),
            threshold=self.config.get("relevance_threshold", 0.3),
            blackboard=self.blackboard,
            fallback_base_url=self.config.get("ollama_fallback_url"),
            caller=caller or self.config.get("bus_agent_id") or "researcher-primary",
        )

        # SelfCatalog sidecar (fr_researcher_bbe95f12): corpus entries publish
        # index cards for the librarian to federate. Best-effort — a catalog
        # failure must never break ingest/distill (see the try/excepts around
        # every `_catalog_upsert_*` call site below).
        self.catalog = build_self_catalog(self.config)

        # Addressable passages of stored papers, in the knowledge db
        # (fr_khonliang-researcher_349a59d3). Written at ingest, re-anchored
        # on re-ingest, removed on strike.
        self.passages = PassageStore(self.knowledge.db_path)
        # Which passages each triple was drawn from (summary-tree distills).
        from researcher.triple_passages import TriplePassageStore

        self.triple_passages = TriplePassageStore(self.knowledge.db_path)

        # Research pool for threaded fetching. Thread the readability-fallback
        # config through so worker-mode URL ingestion matches ingest_paper.
        self.research_pool = ResearchPool()
        self.research_pool.register(
            PaperFetcher(readability_fallback=_readability_fallback_cfg(self.config), ocr=self.ocr)
        )

        parser_client = pool.get_client("extractor")
        self.research_pool.register(ListParser(llm_client=parser_client))

        # URL dedup: check knowledge store for existing entries
        self._url_index: Dict[str, str] = {}  # url -> entry_id
        self._build_url_index()

        # One-time migration from tag-based status to EntryStatus
        self._migrate_status()

    def _build_url_index(self):
        """Build URL index from existing knowledge entries."""
        from researcher.fetcher import extract_arxiv_id
        for entry in self.knowledge.get_by_tier(Tier.IMPORTED):
            url = entry.metadata.get("url", "")
            if url:
                self._url_index[url] = entry.id
                # Also index canonical arxiv URL for cross-format dedup
                arxiv_id = extract_arxiv_id(url)
                if arxiv_id:
                    self._url_index[f"https://arxiv.org/abs/{arxiv_id}"] = entry.id
            original = entry.metadata.get("original_url", "")
            if original:
                self._url_index[original] = entry.id
            doi = entry.metadata.get("doi", "")
            if isinstance(doi, str) and doi:
                self._url_index[f"https://doi.org/{doi}"] = entry.id
            arxiv_id = entry.metadata.get("arxiv_id", "")
            if isinstance(arxiv_id, str) and arxiv_id:
                self._url_index.setdefault(f"https://arxiv.org/abs/{arxiv_id}", entry.id)
            if "paper" in (entry.tags or []):
                key, _ = _paper_title_keys(
                    entry.metadata, entry.title, _has_paper_ids(entry.metadata, url),
                )
                if key:
                    self._url_index.setdefault(key, entry.id)

    def _migrate_status(self):
        """One-time migration: backfill EntryStatus from tags for existing entries."""
        migrated = 0
        for entry in self.knowledge.get_by_status(EntryStatus.ACTIVE):
            tags = entry.tags or []
            if "undistilled" in tags:
                self.knowledge.set_status(entry.id, EntryStatus.INGESTED)
                migrated += 1
            elif "distilled" in tags or "summary" in tags:
                self.knowledge.set_status(entry.id, EntryStatus.DISTILLED)
                migrated += 1
        if migrated:
            logger.info("Migrated %d entries from tag-based to EntryStatus", migrated)

    def start(self):
        """Start the research pool workers."""
        self.research_pool.start(workers=5)

    def stop(self):
        """Stop the research pool."""
        self.research_pool.stop()

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def _known_entry(self, key: str, *aliases: "str | None") -> Optional[str]:
        """Entry id already indexed under ``key``; also indexes ``aliases``."""
        entry_id = self._url_index.get(key)
        if entry_id:
            logger.info("Paper already ingested (%s)", safe_url_ref(key))
            for alias in aliases:
                if alias:
                    self._url_index[alias] = entry_id
        return entry_id

    def _known_by_title(self, match_keys: "List[str]", *aliases: "str | None") -> Optional[str]:
        for key in match_keys:
            known = self._known_entry(key, *aliases)
            if known:
                return known
        return None

    async def _known_by_identity(
        self, result: FetchResult, config, *aliases: "str | None",
    ) -> "tuple[Optional[str], Dict[str, str]]":
        """Recognise a page with no DOI or arXiv URL (a USENIX landing page) as
        a paper already stored under another URL, usually its arXiv copy.

        Checks, cheapest first: the arXiv ID / DOI the page declares, a stored
        paper with the same title, then an OpenAlex / Semantic Scholar lookup by
        title (only for pages that declare ``citation_title``, i.e. look like a
        paper). Returns ``(entry_id, {})`` on a match, else ``(None, ids)``
        with the arXiv ID / DOI found, so the new entry is indexed under them
        and a later ingest of its arXiv copy dedups against it.
        """
        meta = result.metadata
        arxiv_id = meta.get("page_arxiv_id") or ""
        doi = meta.get("page_doi") or ""

        def known_by_ids(arxiv_id: str, doi: str) -> Optional[str]:
            keys = []
            if arxiv_id:
                keys.append(f"https://arxiv.org/abs/{arxiv_id}")
            if doi:
                keys.append(f"https://doi.org/{doi}")
            for key in keys:
                known = self._known_entry(key, *aliases)
                if known:
                    return known
            return None

        identity_via = ""
        _, match_keys = _paper_title_keys(meta, result.title, bool(arxiv_id or doi))
        known = known_by_ids(arxiv_id, doi) or self._known_by_title(match_keys, *aliases)
        if known:
            return known, {}
        if meta.get("citation_title") and not (arxiv_id and doi):
            # A work whose identifiers contradict the ones the page declares is
            # a different paper with the same title.
            matches = [
                m for m in await lookup_by_title(meta["citation_title"], _open_access_cfg(config))
                if not (doi and m.doi and m.doi != doi and not arxiv_id_from_doi(m.doi))
                and not (arxiv_id and (m.arxiv_id or arxiv_id_from_doi(m.doi) or arxiv_id) != arxiv_id)
            ]
            arxiv_ids = {m.arxiv_id or arxiv_id_from_doi(m.doi) or "" for m in matches} - {""}
            # A preprint and its conference version often come back as two
            # works sharing one arXiv ID; that still identifies the page. Two
            # arXiv IDs mean several papers share the title, so none is used,
            # and a DOI is only adopted from a single, unambiguous match.
            if len(arxiv_ids) <= 1:
                found_arxiv = next(iter(arxiv_ids), "")
                found_doi = matches[0].doi if len(matches) == 1 else ""
                known = known_by_ids(found_arxiv, found_doi)
                if known:
                    return known, {}
                if (found_arxiv and not arxiv_id) or (found_doi and not doi):
                    if not (arxiv_id or doi):
                        identity_via = "title_lookup"
                    arxiv_id = arxiv_id or found_arxiv
                    doi = doi or found_doi
        ids = {k: v for k, v in (("arxiv_id", arxiv_id), ("doi", doi)) if v}
        if ids and identity_via:
            ids["ids_via"] = identity_via
        return None, ids

    async def _prefer_declared_pdf(self, result: FetchResult, readability) -> FetchResult:
        """Swap an abstract-only landing page for the PDF it declares in
        ``citation_pdf_url`` (USENIX, ACL Anthology, PMLR, journal platforms).

        Only when the landing page is short, since a page that already has the
        full text needs no PDF. A failed PDF fetch keeps the landing page. The
        result keeps the landing URL, so dedup and the entry id don't change.
        """
        pdf_url = result.metadata.get("citation_pdf_url")
        if not pdf_url or len(result.content.split()) >= _LANDING_PAGE_MAX_WORDS:
            return result
        try:
            pdf = await fetch_url(pdf_url, readability_fallback=readability, **fetch_options(self))
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - keep the landing page
            logger.warning(
                "Declared PDF %s failed (%s); keeping the landing page",
                safe_url_ref(pdf_url), type(exc).__name__,
            )
            return result
        if len(pdf.content.split()) <= len(result.content.split()):
            return result
        pdf.url = result.url
        pdf.title = result.title or pdf.title
        pdf.metadata = {
            **result.metadata,
            **pdf.metadata,
            "pdf_url": pdf_url,
            "landing_url": result.url,
        }
        return pdf

    async def ingest_paper(self, url: str, *, _recovered: bool = False) -> Optional[str]:
        """Fetch a paper and store as Tier 2. Returns the entry_id (the existing
        one for a duplicate). Raises FetchBlockedError when the site refuses the
        fetch, or its subclass FetchNoContentError when the page has no paper text.

        ``url`` may also be a bare DOI (``10.x/...`` or ``doi:10.x/...``). When
        the URL carries a DOI, or a blocked/empty page declares one, an open copy
        (arXiv first, else an open-access PDF) is fetched instead of the
        publisher page (fr_khonliang-researcher_2853db35).
        """
        # Check for existing
        if url in self._url_index:
            logger.info("Paper already ingested: %s", url)
            return self._url_index[url]

        config = getattr(self, "config", None)
        # config / fetcher block may be absent (__new__ test pipes) or
        # malformed (`fetcher: null`, a bare string); the helpers fail-close.
        readability = _readability_fallback_cfg(config)
        ocr_options = fetch_options(self)
        # DOI first: extract_arxiv_id matches any NNNN.NNNNN run, so it would
        # misread a DOI such as 10.1109/ISCA59077.2024.00078 as arXiv 9077.2024.
        doi = extract_doi(url)
        if not doi:
            # IEEE /document/N links carry only IEEE's article number.
            article_number = ieee_article_number(url)
            if article_number:
                doi = await ieee_doi(article_number, _fetcher_cfg(config).get("ieee"))
        doi_url = f"https://doi.org/{doi}" if doi else None
        open_copy: "OpenCopy | None" = None
        source: "SourceMatch | None" = None
        if doi_url:
            known = self._known_entry(doi_url, url)
            if known:
                return known
            open_copy = await resolve_open_copy(doi, _open_access_cfg(config))
            if open_copy and open_copy.arxiv_id:
                source = ARXIV_SOURCE.for_id(open_copy.arxiv_id)
        else:
            source = match_source(url, disabled_adapters(_fetcher_cfg(config).get("adapters")))

        result = None
        identity: Dict[str, str] = {}
        if source:
            canonical_url = source.canonical_url
            known = self._known_entry(canonical_url, url, doi_url)
            if known:
                return known
            try:
                result = await source.adapter.fetch(source, readability_fallback=readability, **ocr_options)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - DOI input: try the publisher page
                if not doi:
                    raise
                logger.warning(
                    "%s copy for DOI %s failed (%s); fetching the DOI directly",
                    source.adapter.name, doi, type(exc).__name__,
                )
        if result is None:
            # A bare DOI is not fetchable; its doi.org link redirects to the publisher.
            direct_url = doi_url if doi_url and not is_http_url(url) else url
            if open_copy and open_copy.url:
                try:
                    result = await fetch_url(open_copy.url, readability_fallback=readability, **ocr_options)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - fall back to the publisher page
                    logger.warning(
                        "Open copy for DOI %s failed (%s); fetching %s directly",
                        doi, type(exc).__name__, safe_url_ref(direct_url),
                    )
            if result is None:
                try:
                    result = await fetch_url(direct_url, readability_fallback=readability, **ocr_options)
                except FetchBlockedError as blocked:
                    page_doi, page_arxiv = extract_page_identifiers(blocked.page_html)
                    if not _recovered and (page_arxiv or (page_doi and page_doi != doi)):
                        # The blocked page declared its own identifiers: ingest
                        # through those (once) and alias this URL to the result.
                        target = (
                            f"https://arxiv.org/abs/{page_arxiv}" if page_arxiv
                            else f"doi:{page_doi}"
                        )
                        logger.info(
                            "%s blocked; retrying via declared %s",
                            safe_url_ref(direct_url), "arXiv ID" if page_arxiv else "DOI",
                        )
                        entry_id = await self.ingest_paper(target, _recovered=True)
                        if entry_id:
                            self._url_index[url] = entry_id
                            if doi_url:
                                self._url_index[doi_url] = entry_id
                        return entry_id
                    if doi:
                        raise type(blocked)(
                            f"{blocked} No usable open-access copy found for DOI {doi}.",
                            url=blocked.url,
                        ) from None
                    if ieee_article_number(url):
                        ieee_cfg = _fetcher_cfg(config).get("ieee")
                        has_key = isinstance(ieee_cfg, dict) and bool(ieee_cfg.get("api_key"))
                        hint = (
                            "IEEE Xplore links only carry IEEE's article number, and the "
                            "IEEE Xplore API lookup found no DOI for it: pass the paper's "
                            "DOI (doi:10.1109/...) instead."
                            if has_key else
                            "IEEE Xplore links only carry IEEE's article number: pass the "
                            "paper's DOI (doi:10.1109/...) instead, or set "
                            "fetcher.ieee.api_key to look it up."
                        )
                        raise type(blocked)(f"{blocked} {hint}", url=blocked.url) from None
                    raise
            if doi_url:
                canonical_url = doi_url
            else:
                resolved_arxiv_id = extract_arxiv_id(result.url)
                if resolved_arxiv_id:
                    canonical_url = f"https://arxiv.org/abs/{resolved_arxiv_id}"
                else:
                    canonical_url = result.url

            known = self._known_entry(canonical_url, url, doi_url)
            if known:
                return known
            if not doi_url:
                known, identity = await self._known_by_identity(result, config, canonical_url, url)
                if known:
                    return known
            if not _adapter_disabled(config, "citation_pdf_url"):
                result = await self._prefer_declared_pdf(result, readability)

        if identity:
            result.metadata = {**result.metadata, **identity}
        if doi:
            result.metadata = {**result.metadata, "doi": doi}
            if open_copy:
                result.metadata["open_copy_via"] = open_copy.source
                if open_copy.title and not result.title:
                    result.title = open_copy.title

        if not result.content.strip():
            # fetch_url already raises for this; fetch_arxiv does not. Raise
            # so batch callers list the URL as failed (bug 8f9c7842).
            from urllib.parse import urlparse

            from researcher.fetcher import FetchNoContentError

            parsed = urlparse(url)
            raise FetchNoContentError(
                f"{safe_url_ref(url)} returned no extractable text.",
                url=url if not (parsed.username or parsed.password) else None,
            )

        # The same paper reached through another source (its arXiv copy after
        # a USENIX landing page, or the reverse) is stored once.
        # Re-checked here because the PDF fetch above yields: another ingest
        # may have stored the paper meanwhile.
        identity_keys = [
            f"https://arxiv.org/abs/{identity['arxiv_id']}" if identity.get("arxiv_id") else "",
            f"https://doi.org/{identity['doi']}" if identity.get("doi") else "",
        ]
        for key in filter(None, identity_keys):
            known = self._known_entry(key, canonical_url, url, doi_url)
            if known:
                return known
        title_index, match_keys = _paper_title_keys(
            result.metadata, result.title, _has_paper_ids(result.metadata, canonical_url),
        )
        known = self._known_by_title(match_keys, canonical_url, url, doi_url)
        if known:
            return known

        # Store as Tier 2 — use canonical URL for consistent IDs
        import hashlib
        entry_id = hashlib.sha256(canonical_url.encode()).hexdigest()[:16]

        entry = KnowledgeEntry(
            id=entry_id,
            tier=Tier.IMPORTED,
            title=result.title or result.url,
            content=result.content,
            source=canonical_url,
            scope="research",
            tags=["paper"],
            status=EntryStatus.INGESTED,
            metadata={
                "url": canonical_url,
                "original_url": url if url != canonical_url else "",
                "fetched_url": result.url if result.url != canonical_url else "",
                "fetched_at": result.fetched_at,
                **result.metadata,
            },
        )
        self.knowledge.add(entry)
        self.sync_passages(entry)
        self._url_index[canonical_url] = entry_id
        if url != canonical_url:
            self._url_index[url] = entry_id
        if doi_url:
            self._url_index[doi_url] = entry_id
        if identity.get("arxiv_id"):
            self._url_index.setdefault(f"https://arxiv.org/abs/{identity['arxiv_id']}", entry_id)
        if identity.get("doi"):
            self._url_index.setdefault(f"https://doi.org/{identity['doi']}", entry_id)
        if title_index:
            self._url_index.setdefault(title_index, entry_id)

        self.digest.record(
            summary=f"Ingested paper: {result.title or url}",
            source="pipeline",
            audience="research",
            tags=["ingested"],
            metadata={"entry_id": entry_id, "url": url},
        )

        logger.info("Ingested paper %s: %s", entry_id, result.title)
        return entry_id

    async def ingest_url_with_body(
        self, url: str, body: str, *, title: str = "",
        content_type: str = "text/markdown",
    ) -> Optional[str]:
        """Ingest a URL whose body was fetched OUTSIDE the service (browser-grade
        WebFetch, Playwright, an external distiller) — the recovery path for
        ``fetch_paper`` blocked-fetch failures (403/429/503, or a known anti-bot
        host) where the service itself can't retrieve the page.

        Stores an entry in the same Tier.IMPORTED / ``["paper"]`` / INGESTED
        shape as ``ingest_paper`` success. ``source`` is the URL,
        arxiv-canonicalized (``https://arxiv.org/abs/<id>``) the same way
        ``ingest_paper`` does so the two ingest paths dedupe + backlink to one
        entry; the caller-supplied URL is preserved in ``metadata.original_url``
        when it differs. No fetch or /tmp round-trip. Returns the entry_id, the
        existing id on a duplicate, or None on empty body.
        """
        import hashlib
        import time

        from researcher.fetcher import (
            ContentFormat,
            _convert,
            _detect_format,
            is_http_url,
            safe_url_ref,
        )

        # The tool contracts on "a URL" and stores it as the entry ``source`` /
        # dedupe key — reject non-http(s) inputs (file://, bare strings) so they
        # can't pollute the knowledge store. Raise rather than return None so the
        # caller surfaces a distinct error, not "no extractable content".
        if not is_http_url(url):
            raise ValueError("url must be an absolute http(s) URL")
        # is_http_url tolerates surrounding whitespace; strip before the url is
        # used as the canonical/source/dedupe key so " https://x " doesn't store
        # a space-padded source or split dedupe across padded/unpadded variants.
        url = url.strip()
        safe_ref = safe_url_ref(url)

        # Dedupe on the (arxiv-canonicalized) URL, matching ingest_paper so an
        # arxiv page ingested either way collapses to one entry.
        arxiv_id = extract_arxiv_id(url)
        canonical_url = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else url
        if canonical_url in self._url_index:
            logger.info("URL already ingested: %s", safe_ref)
            if url != canonical_url:
                self._url_index[url] = self._url_index[canonical_url]
            return self._url_index[canonical_url]

        if not body or not body.strip():
            logger.warning("Empty body supplied for %s", safe_ref)
            return None

        # Normalize content_type here too — the server/agent surfaces strip+
        # default, but a direct pipeline caller passing "" would otherwise hit
        # _detect_format("", "") → HTML default and store a blank value.
        content_type = (content_type or "").strip() or "text/markdown"

        # Convert the caller-supplied body through the same converters fetch
        # uses (strip HTML, pass markdown/text through). Detect format from the
        # content_type, NOT the URL — a ".pdf" URL with a markdown/text body
        # would otherwise misroute through the HTML converter and lose markdown
        # title extraction / the TEXT first-line title fallback. The body is
        # text, so a PDF classification can't apply: treat it as TEXT.
        fmt = _detect_format("", content_type)
        if fmt == ContentFormat.PDF:
            fmt = ContentFormat.TEXT
        extracted_title, content = _convert(body, fmt)
        if not content.strip():
            logger.warning("Body for %s had no extractable text", safe_ref)
            return None

        entry_id = hashlib.sha256(canonical_url.encode()).hexdigest()[:16]
        entry = KnowledgeEntry(
            id=entry_id,
            tier=Tier.IMPORTED,
            title=(title or "").strip() or extracted_title or canonical_url,
            content=content,
            source=canonical_url,
            scope="research",
            tags=["paper"],
            status=EntryStatus.INGESTED,
            metadata={
                "url": canonical_url,
                "original_url": url if url != canonical_url else "",
                # No separate fetched URL (caller supplied the body); kept for
                # metadata-schema parity with ingest_paper.
                "fetched_url": "",
                "fetched_at": time.time(),
                "source": "url_with_body",
                "content_type": content_type,
            },
        )
        self.knowledge.add(entry)
        self.sync_passages(entry)
        self._url_index[canonical_url] = entry_id
        if url != canonical_url:
            self._url_index[url] = entry_id
        # Same title key _build_url_index gives it, so a landing page ingested
        # later matches it before and after a restart alike.
        title_index, _ = _paper_title_keys(
            entry.metadata, entry.title, _has_paper_ids(entry.metadata, canonical_url),
        )
        if title_index:
            self._url_index.setdefault(title_index, entry_id)

        self.digest.record(
            summary=f"Ingested URL (caller body): {entry.title}",
            source="pipeline",
            audience="research",
            tags=["ingested"],
            # safe_ref (not raw url) — the digest is an audit trail and has no
            # functional need for query tokens that the raw URL may carry.
            metadata={"entry_id": entry_id, "url": safe_ref},
        )
        logger.info("Ingested url_with_body %s: %s", entry_id, entry.title)
        return entry_id

    async def ingest_paper_list(self, url: str) -> List[PaperReference]:
        """Fetch an awesome-list and extract paper references."""
        from researcher.fetcher import fetch_raw

        raw = await fetch_raw(url)
        client = self.pool.get_client("extractor")
        papers = await parse_paper_list(raw, client)

        self.digest.record(
            summary=f"Parsed paper list from {url}: {len(papers)} papers found",
            source="pipeline",
            audience="research",
            tags=["list_parsed"],
            metadata={"url": url, "count": len(papers)},
        )

        return papers

    async def ingest_papers_from_list(
        self,
        papers: List[PaperReference],
        max_concurrent: int = 5,
        failures: Optional[List[tuple]] = None,
    ) -> List[str]:
        """Fetch and ingest multiple papers concurrently. Returns entry_ids.

        When ``failures`` is given, each paper whose ingest raised is appended
        to it as ``(url, exception)`` so callers can report which URLs failed
        and why instead of only a count.
        """
        sem = asyncio.Semaphore(max_concurrent)
        entry_ids = []

        async def _fetch_one(paper: PaperReference):
            async with sem:
                eid = await self.ingest_paper(paper.url)
                if eid:
                    entry_ids.append(eid)

        results = await asyncio.gather(
            *[_fetch_one(p) for p in papers],
            return_exceptions=True,
        )
        if failures is not None:
            failures.extend(
                (paper.url, res)
                for paper, res in zip(papers, results)
                if isinstance(res, BaseException)
            )
        return entry_ids

    # ------------------------------------------------------------------
    # Relevance scoring
    # ------------------------------------------------------------------

    async def score_relevance(self, entry_id: str) -> Dict[str, float]:
        """Score a paper's relevance to all projects. Returns {project: score}."""
        entry = self.knowledge.get(entry_id)
        if not entry:
            return {}
        scores = await self.relevance.score(entry.title, entry.content)
        # The entry may have been struck during the await; add() is an upsert
        # and would resurrect it.
        if scores and self.knowledge.get(entry_id) is not None:
            entry.metadata["relevance_scores"] = scores
            self.knowledge.add(entry)
        return scores

    async def filter_irrelevant(self, entry_id: str) -> bool:
        """Check relevance and skip if below threshold for all projects.

        Returns True if paper was skipped, False if it should proceed.
        """
        entry = self.knowledge.get(entry_id)
        if not entry:
            return False

        relevant, scores = await self.relevance.is_relevant(entry.title, entry.content)
        # Struck during the await (strike_paper): add() is an upsert and would
        # resurrect the paper, and distill() would then rebuild its artifacts.
        if self.knowledge.get(entry_id) is None:
            return True
        if scores:
            entry.metadata["relevance_scores"] = scores
            self.knowledge.add(entry)

        if not relevant:
            self.knowledge.set_status(entry_id, EntryStatus.SKIPPED)
            max_score = max(scores.values()) if scores else 0
            # Record negative signal for adaptive learning
            await self.relevance.record_signal(
                entry.title, entry.content, "negative"
            )
            logger.info(
                "Skipped (relevance %.2f < %.2f): %s",
                max_score,
                self.relevance.threshold,
                entry.title[:60],
            )
            self.digest.record(
                summary=f"Skipped irrelevant paper: {entry.title} (max relevance: {max_score:.2f})",
                source="pipeline",
                audience="research",
                tags=["skipped", "relevance"],
                metadata={"entry_id": entry_id, "scores": scores},
            )
            return True

        return False

    # ------------------------------------------------------------------
    # Distillation
    # ------------------------------------------------------------------

    async def _safe_release_lock(
        self, entry_id: str, retries: int = 3, backoff_s: float = 0.2
    ) -> bool:
        """Release the distill lock, retrying a transient DB outage before
        giving up — and logging loudly + distinctly if every attempt fails.

        Returns True once the lock is confirmed no longer held by us, False
        if every retry was exhausted and it's still stuck (codex P2 round 5)
        — callers use this to set ``DistillResult.stuck`` so a caller/monitor
        can tell "will retry soon" from "needs a process restart to recover",
        rather than reporting a leaked lock as an ordinary retryable outcome.

        An unguarded ``release()`` raising here would mask whatever result
        ``distill()`` already computed (success, FAILED, or the pre-LLM
        errored path) by propagating instead of returning it — so failures
        are always swallowed. But swallowing silently is itself a hazard
        (codex P1, bug 706df96b): if release never succeeds, the lock stays
        claimed by this (still-live) process forever. ``DistillWorker.get_next``
        skips live-locked entries, so a stuck lock is otherwise
        indistinguishable from a healthy in-flight distill — the paper falls
        out of the retry drain cycle until this process restarts, with no
        signal that anything is wrong (worse than the pre-fix crash, which was
        at least visible).

        Retry with a short backoff first, since the underlying cause
        (transient DB-open failure) usually clears within milliseconds. If
        every attempt fails, log at ERROR with a "STUCK LOCK" marker so this
        specific unrecoverable state is grep/alert-distinguishable from the
        normal "pending, will retry" case. A NON-transient ``OperationalError``
        (e.g. a genuine schema bug) is not retried — it's re-raised
        immediately (codex P1 round 2) so it surfaces loudly instead of
        masquerading as a stuck-but-benign lock.

        If cancelled while backing off (e.g. process shutdown mid-retry —
        codex P2 round 5), the backoff sleep's ``CancelledError`` would
        otherwise propagate straight out of this coroutine (and out of
        ``distill()``'s ``finally``) before ever attempting the lock delete
        again, stranding it needlessly. Make one best-effort synchronous
        release attempt first, then let the cancellation propagate as normal
        — this coroutine must still honor cancellation, just not at the cost
        of skipping an already-due retry that was right there.
        """
        last_exc: Optional[Exception] = None
        for attempt in range(retries):
            try:
                self.locks.release(entry_id)
                return True
            except sqlite3.OperationalError as exc:
                if not _is_transient_sqlite_error(exc):
                    logger.error(
                        "distill: lock release for %s hit a NON-transient DB "
                        "error — raising rather than retrying: %s",
                        entry_id, exc,
                    )
                    raise
                last_exc = exc
                if attempt < retries - 1:
                    try:
                        await asyncio.sleep(backoff_s)
                    except asyncio.CancelledError:
                        # Never swallow CancelledError — that would break
                        # task-cancellation semantics. Best-effort release
                        # attempt, then always propagate the cancellation
                        # regardless of whether the release succeeded.
                        try:
                            self.locks.release(entry_id)
                        except Exception:
                            pass
                        raise
        logger.error(
            "distill: STUCK LOCK for %s — lock release failed %d/%d attempts; "
            "this paper's distill lock is now held by a still-live owner and "
            "will NOT be retried by the embedded worker until this process "
            "restarts (codex P1, bug 706df96b): %s",
            entry_id, retries, retries, last_exc,
        )
        return False

    # ------------------------------------------------------------------
    # Distill queue: INGESTED entries plus FAILED ones still owed a retry
    # ------------------------------------------------------------------

    def _distill_retry_policy(self) -> tuple[int, float]:
        cfg = self.config.get("distill_retry") or {}
        return (
            max(1, int(cfg.get("max_attempts", 3))),
            max(0.0, float(cfg.get("backoff_s", 3600))),
        )

    def _mark_distill_failed(
        self, entry_id: str, error: str, *, previous: Optional[EntryStatus] = None
    ) -> None:
        """Record the attempt and set FAILED, so the queue can retry the
        entry after a backoff until ``distill_retry.max_attempts``.

        ``previous`` DISTILLED means the failed run never touched the paper's
        earlier summary and triples: the paper goes back to DISTILLED and the
        failure is recorded as a re-distill failure, outside the retry budget
        of first distills."""
        entry = self.knowledge.get(entry_id)
        if entry is not None:
            meta = dict(entry.metadata or {})
            meta.pop("distill_storing", None)
            meta.pop("distill_previous", None)
            if previous == EntryStatus.DISTILLED:
                meta["last_redistill_error"] = str(error)[:500]
                meta["last_redistill_failed_at"] = time.time()
            else:
                meta["distill_attempts"] = int(meta.get("distill_attempts") or 0) + 1
                meta["last_distill_error"] = str(error)[:500]
                meta["last_distill_failed_at"] = time.time()
            entry.metadata = meta
            self.knowledge.add(entry)
        self.knowledge.set_status(
            entry_id,
            EntryStatus.DISTILLED if previous == EntryStatus.DISTILLED else EntryStatus.FAILED,
        )

    def _clear_distill_failures(self, entry_id: str) -> None:
        """Drop the failure record once a distill succeeds, so a later
        re-distill starts with a fresh retry budget. Best effort: the
        entry is already durably DISTILLED."""
        try:
            entry = self.knowledge.get(entry_id)
            meta = dict((entry.metadata or {}) if entry else {})
            keys = ("distill_attempts", "last_distill_error", "last_distill_failed_at",
                    "last_redistill_error", "last_redistill_failed_at", "distill_storing",
                    "distill_previous")
            if entry is None or not any(key in meta for key in keys):
                return
            for key in keys:
                meta.pop(key, None)
            entry.metadata = meta
            self.knowledge.add(entry)
        except sqlite3.OperationalError:
            logger.warning("could not clear distill failure record for %s", entry_id, exc_info=True)

    def _failed_retry_state(self, entry: KnowledgeEntry, now: float) -> str:
        """``due``, ``waiting`` (in backoff) or ``exhausted``. An entry
        failed before attempts were recorded counts as one attempt, due."""
        max_attempts, backoff_s = self._distill_retry_policy()
        meta = entry.metadata or {}
        attempts = int(meta.get("distill_attempts") or 1)
        if attempts >= max_attempts:
            return "exhausted"
        failed_at = meta.get("last_distill_failed_at")
        if isinstance(failed_at, (int, float)) and now < failed_at + backoff_s * attempts:
            return "waiting"
        return "due"

    def distill_queue(self) -> List[KnowledgeEntry]:
        """Entries a drainer should distill now: every INGESTED entry, then
        FAILED entries whose retry is due. A FAILED entry used to drop out
        of the queue for good (and out of every pending count)."""
        now = time.time()
        queue = list(self.knowledge.get_by_status(EntryStatus.INGESTED, tier=Tier.IMPORTED))
        queue.extend(
            e for e in self.knowledge.get_by_status(EntryStatus.FAILED, tier=Tier.IMPORTED)
            if self._failed_retry_state(e, now) == "due"
        )
        return queue

    def distill_queue_counts(self) -> Dict[str, int]:
        """``pending`` (INGESTED), ``retrying`` (FAILED, retry due or in
        backoff) and ``failed`` (FAILED, attempts exhausted)."""
        now = time.time()
        counts = {
            "pending": len(self.knowledge.get_by_status(EntryStatus.INGESTED, tier=Tier.IMPORTED)),
            "retrying": 0,
            "failed": 0,
        }
        for e in self.knowledge.get_by_status(EntryStatus.FAILED, tier=Tier.IMPORTED):
            key = "failed" if self._failed_retry_state(e, now) == "exhausted" else "retrying"
            counts[key] += 1
        return counts

    def _distill_llm_slots(self) -> asyncio.Semaphore:
        """Pipeline-wide cap on distill extraction/assessment calls, shared
        by concurrent distills (embedded worker plus MCP distill tools)."""
        # Keyed by loop: a semaphore binds to the loop it first waits on,
        # and CLI paths may drive one pipeline from several asyncio.run()s.
        loop = asyncio.get_running_loop()
        held = getattr(self, "_llm_slots", None)
        if held is None or held[0] is not loop:
            held = (loop, asyncio.Semaphore(max(1, int(self.config.get("distill_llm_concurrency", 2)))))
            self._llm_slots = held
        return held[1]

    def _projects_to_assess(self, entry: KnowledgeEntry) -> Dict[str, Any]:
        """Projects a distill assesses ``entry`` against.

        A project is skipped only when the entry has a relevance score for
        it below ``relevance_threshold``; a missing score (entry never
        scored, or the project was added later) still gets assessed."""
        projects = self.config.get("projects", {}) or {}
        scores = (entry.metadata or {}).get("relevance_scores") or {}
        threshold = float(self.config.get("relevance_threshold", 0.3))
        return {
            name: cfg for name, cfg in projects.items()
            if not isinstance(scores.get(name), (int, float)) or scores[name] >= threshold
        }

    async def distill(self, entry_id: str) -> DistillResult:
        """Run full distillation pipeline on a stored paper.

        Step 1: Summarize (model selected by paper size — needs raw paper)
        Step 2: Extract + Assess in parallel (3B model — both use summary)
        """
        # Pre-LLM DB window (entry lookup, lock claim, PROCESSING flip): guard
        # each step individually. A transient DB-open failure here must not
        # propagate uncaught (that surfaced as an unhandled OperationalError
        # crashing the ingest job at phase=error — bug 706df96b) and must not
        # burn the entry to FAILED, since a FAILED entry waits out a retry
        # backoff and spends one of its distill_retry attempts. Leave
        # status untouched (normally still INGESTED) so the next drain cycle
        # naturally retries once the transient condition clears.
        #
        # Narrowly ``sqlite3.OperationalError`` (codex P2 round 1, bug
        # 706df96b), not bare ``Exception`` — but ``OperationalError`` ITSELF
        # covers both transient conditions (can't open/lock the file) and
        # persistent bugs (missing table/column, malformed SQL), so also
        # check ``_is_transient_sqlite_error`` and re-raise anything that
        # isn't (codex P1 round 2). A genuine programming bug must keep
        # propagating and surfacing loudly instead of being silently
        # converted into an infinite skip-and-retry.
        try:
            entry = self.knowledge.get(entry_id)
        except sqlite3.OperationalError as exc:
            if not _is_transient_sqlite_error(exc):
                raise
            logger.warning("distill: entry lookup failed for %s", entry_id, exc_info=True)
            # Carry the real entry_id/title through rather than a literal
            # "ERROR" (codex P3 round 11) — batch callers (distill_pending,
            # `cli distill --all`) render this DistillResult's title
            # directly (e.g. "[error] {title}"), and a hard-coded "ERROR"
            # made it impossible to tell WHICH paper needs attention without
            # digging through logs. The entry itself couldn't be looked up
            # here, so there's no real title available — fall back to the
            # entry_id itself (still identifies the paper) rather than a
            # generic placeholder.
            return DistillResult(entry_id=entry_id, title=entry_id, errored=True)
        if not entry:
            return DistillResult(entry_id=entry_id, title="NOT FOUND", not_found=True)

        result = DistillResult(entry_id=entry_id, title=entry.title)
        storing = False

        # Take the distill lock. If a LIVE owner already holds it, another drainer
        # is on this paper — skip rather than double-distill (bug abfe679b).
        try:
            claimed = self.locks.claim(entry_id)
        except sqlite3.OperationalError as exc:
            if not _is_transient_sqlite_error(exc):
                raise
            logger.warning("distill: lock claim failed for %s", entry_id, exc_info=True)
            result.errored = True
            return result

        if not claimed:
            logger.info("Distill skipped for %s — held by a live owner", entry_id)
            # A skip is NOT a successful distill (no summary/triples produced) and
            # NOT a failure. success stays False so distilled-counters
            # (sum(r.success)) correctly exclude it; skipped=True lets the few
            # failure-recording callers branch so they don't misreport it as an
            # error. (abfe679b)
            result.skipped = True
            return result

        try:
            # Read under the claim: another drainer may have changed it since
            # our first read. DISTILLED means intact output a failed run keeps;
            # the durable marker says so to orphan recovery after a kill (and
            # drops any stale storing mark: that store finished).
            claimed_entry = self.knowledge.get(entry_id)
            previous = (claimed_entry or entry).status
            self._set_distill_markers(claimed_entry, previous == EntryStatus.DISTILLED)
            still_exists = self.knowledge.set_status(entry_id, EntryStatus.PROCESSING)
        except sqlite3.OperationalError as exc:
            if not _is_transient_sqlite_error(exc):
                await self._safe_release_lock(entry_id)
                raise
            logger.warning("distill: PROCESSING flip failed for %s", entry_id, exc_info=True)
            released = await self._safe_release_lock(entry_id)
            result.errored = True
            result.stuck = not released
            return result
        if not still_exists:
            # Struck (possibly by another process) between our read and claim.
            released = await self._safe_release_lock(entry_id)
            result.title = "NOT FOUND"
            result.not_found = True
            result.stuck = not released
            return result

        try:
            # Step 1: Summarize (must complete before extraction/assessment).
            # A paper one call can't read whole is summarized as a tree
            # over its passages; the summarizer then reads the top level.
            from researcher.summary_tree import SummaryTreeError

            try:
                tree = await self._summary_tree(entry)
            except SummaryTreeError as exc:
                # One section the model would not summarize must not fail the
                # paper: summarize it in one call (truncated, no passage citations).
                logger.warning("Summary tree failed for %s, summarizing in one call: %s", entry_id, exc)
                result.summary_fallback = str(exc)[:500]
                tree = None
            if tree is None:
                summary_resp = await self.summarizer.handle(entry.content)
            else:
                summary_resp = await self.summarizer.handle(
                    tree.reduce_input, context={"sections": True}
                )
            if not summary_resp.get("success"):
                if "http_status" in summary_resp:
                    result.error = (
                        f"Summarizer model {summary_resp['model_used']!r} not found "
                        f"(HTTP {summary_resp['http_status']})"
                    )
                logger.warning(
                    "Summarization failed for %s%s",
                    entry_id, f": {result.error}" if result.error else "",
                )
                if previous != EntryStatus.DISTILLED:
                    # A reclaimed crashed run may have left partial output.
                    self._clear_distillation_artifacts(entry_id)
                self._mark_distill_failed(
                    entry_id,
                    result.error or summary_resp.get("error") or "summarization failed",
                    previous=previous,
                )
                return result
            result.summary = summary_resp["summary"]
            # The extractor reads the summary with its [P#] labels still in
            # place, so each triple can cite the passages it came from.
            cited_text = None
            if tree is not None:
                from researcher.summary_tree import split_citations

                cited_text = json.dumps(result.summary, indent=2)
                citations = (
                    split_citations(result.summary, tree.labels)
                    if isinstance(result.summary, dict) else {}
                )
                result.summary_tree = tree.metadata(citations)
                result.passage_summaries = tree.passage_summaries()

            # Step 2: Extract triples + assess the relevant projects, at
            # most ``distill_llm_concurrency`` LLM calls at a time (all of
            # them at once overloaded a single GPU with model swaps).
            summary_text = json.dumps(result.summary, indent=2)
            projects = self._projects_to_assess(entry)
            llm_slots = self._distill_llm_slots()

            async def _extract():
                async with llm_slots:
                    resp = await self.extractor.handle(cited_text or summary_text)
                return resp.get("triples", []) if resp.get("success") else []

            tasks = [_extract()]
            for proj_name, proj_cfg in projects.items():
                tasks.append(self._assess_project(summary_text, proj_name, proj_cfg, llm_slots))

            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Collect results
            result.triples = results[0] if not isinstance(results[0], Exception) else []
            labels = tree.labels if tree is not None else {}
            for triple in result.triples:
                if isinstance(triple, dict):
                    cite = triple.pop("cite", None)
                    cite = cite if isinstance(cite, list) else []
                    triple["passages"] = list(dict.fromkeys(
                        labels[c] for c in (str(x).strip() for x in cite) if c in labels
                    ))
            for r in results[1:]:
                if isinstance(r, tuple) and r[1] is not None:
                    result.assessments[r[0]] = r[1]
            # Every consumer (store, digest, MCP result) sees the same grounded set.
            result.triples = self._grounded(entry, result.summary, result.triples)

            # Store results — marks the source entry DISTILLED. The durable
            # mark tells orphan recovery a kill from here on may have left
            # partial output (before it, the previous output is intact).
            self._set_distill_storing(entry_id)
            storing = True
            self._store_distillation(entry, result)
            self._clear_distill_failures(entry_id)
        except Exception as exc:
            # An unhandled error (e.g. summarizer timeout) must set a terminal
            # status, not leave the row PROCESSING.
            logger.warning("Distillation failed for %s", entry_id, exc_info=True)
            if storing or previous != EntryStatus.DISTILLED:
                # A mid-_store crash (or an earlier crashed run this one
                # reclaimed) may have left partial summary/triples; clear them
                # so a FAILED row leaves no stale artifacts behind.
                self._clear_distillation_artifacts(entry_id)
                self._mark_distill_failed(entry_id, repr(exc))
            else:
                # Nothing was written: a re-distill keeps the previous output.
                self._mark_distill_failed(entry_id, repr(exc), previous=previous)
            return result
        except BaseException:
            # Cancelled (shutdown, a cancelled job). Before storing, a
            # re-distill's previous output is intact: say so now rather than
            # leave PROCESSING for orphan recovery to scrub. Once storing
            # started, stay PROCESSING so recovery clears the partial output.
            if not storing and previous == EntryStatus.DISTILLED:
                try:
                    self.knowledge.set_status(entry_id, EntryStatus.DISTILLED)
                except Exception:
                    logger.warning("could not restore %s after cancel", entry_id, exc_info=True)
            raise
        finally:
            # Runs before the enclosing return actually hands control back, so
            # mutating ``result`` here is visible on both the success path
            # (falls through below) and the FAILED path (``return result``
            # above already holds this same object by reference).
            if not await self._safe_release_lock(entry_id):
                result.stuck = True

        # Past here the entry is persisted + DISTILLED and the lock is released.
        # Recording the relevance signal is best-effort telemetry — a failure
        # must NOT flip the (already distilled) entry to FAILED.
        try:
            await self.relevance.record_signal(
                entry.title, entry.content, "positive"
            )
        except Exception:
            logger.warning("record_signal failed for %s (entry already distilled)",
                           entry_id, exc_info=True)

        result.success = True
        return result

    async def _assess_project(self, summary_text: str, name: str, cfg: Dict[str, Any],
                              llm_slots: asyncio.Semaphore) -> tuple:
        """``(project, assessment or None)`` for one project."""
        async with llm_slots:
            resp = await self.assessor.handle(
                summary_text,
                context={"project_description": cfg.get("description", "")},
            )
        return name, resp.get("assessment") if resp.get("success") else None

    async def assess_summary(self, entry: KnowledgeEntry,
                             summary_text: str) -> Optional[Dict[str, Any]]:
        """Assess a stored summary against the projects ``entry`` qualifies
        for. ``None`` when projects were due and none produced an assessment
        (the caller keeps the old ones)."""
        projects = self._projects_to_assess(entry)
        if not projects:
            return {}
        llm_slots = self._distill_llm_slots()
        results = await asyncio.gather(
            *(self._assess_project(summary_text, n, c, llm_slots) for n, c in projects.items()),
            return_exceptions=True,
        )
        assessments = {r[0]: r[1] for r in results if isinstance(r, tuple) and r[1] is not None}
        return assessments or None

    def store_assessments(self, entry: KnowledgeEntry, summary: KnowledgeEntry,
                          assessments: Dict[str, Any]) -> None:
        """Replace a summary's assessments and republish the paper's catalog card."""
        summary.metadata = {**(summary.metadata or {}), "assessments": assessments}
        self.knowledge.add(summary)
        result = DistillResult(entry_id=entry.id, title=entry.title,
                               summary=json.loads(summary.content), assessments=assessments,
                               success=True)
        self._catalog_upsert_paper(entry, result)

    def store_paper_triples(
        self, entry_id: str, triples: List[Dict[str, Any]], *, source_texts: Sequence[str]
    ) -> int:
        """Add extractor triples under the paper's ``paper:<id>`` source, and
        link each to the passages it was drawn from (replacing old links).

        Only triples grounded in ``source_texts`` (what the extractor read:
        the summary, the paper) are stored; returns how many were dropped."""
        from researcher.grounding import ground_triples, vocabulary

        triples, dropped = ground_triples(
            (t for t in triples if isinstance(t, dict)), vocabulary(*source_texts)
        )
        if dropped:
            # Counts only: entity names of private documents stay out of logs.
            logger.info("Dropped %d ungrounded triple(s) for %s", len(dropped), entry_id)
        links = getattr(self, "triple_passages", None)
        if links is not None:
            links.remove_entry(entry_id)
        for triple in triples:
            if isinstance(triple, dict) and triple.get("subject") and triple.get("object"):
                predicate = triple.get("predicate", "related_to")
                self.triples.add(
                    subject=triple["subject"],
                    predicate=predicate,
                    obj=triple["object"],
                    confidence=float(triple.get("confidence", 0.7)),
                    source=f"paper:{entry_id}",
                )
                if links is not None and triple.get("passages"):
                    links.link(
                        entry_id,
                        triple["subject"],
                        normalize_predicate(predicate, self.triples.predicate_aliases),
                        triple["object"],
                        triple["passages"],
                    )
        return len(dropped)

    def prune_ungrounded_triples(self, *, apply: bool = False) -> Dict[str, Any]:
        """Report (and with ``apply`` remove) papers' triples that fail the
        grounding rule against the paper's text and stored summary.

        Only this paper's ``paper:<id>`` token is removed, so a fact another
        source also asserts survives. Papers without stored text are skipped."""
        from collections import Counter

        from researcher.grounding import summary_texts, triple_grounded, vocabulary
        from researcher.self_catalog import entry_sensitivity_facets

        stats: Dict[str, Any] = {"papers": 0, "triples": 0, "ungrounded": 0,
                                 "papers_affected": 0, "removed": 0, "private_withheld": 0}
        links = getattr(self, "triple_passages", None)
        top: Counter = Counter()
        rows: Dict[str, List[tuple]] = {}
        for subject, predicate, obj, src in self._triples_for_sources_like("paper:"):
            rows.setdefault(src[len("paper:"):], []).append((subject, predicate, obj, src))
        for entry_id, triples in rows.items():
            paper = self.knowledge.get(entry_id)
            if paper is None or not paper.content:
                continue
            summary = self.knowledge.get(f"{entry_id}_summary")
            vocab = vocabulary(paper.content, *summary_texts(summary.content if summary else ""))
            stats["papers"] += 1
            stats["triples"] += len(triples)
            bad = [t for t in triples if not triple_grounded(t[0], t[2], vocab)]
            if not bad:
                continue
            stats["ungrounded"] += len(bad)
            stats["papers_affected"] += 1
            facets = entry_sensitivity_facets(paper)
            if facets.get("source_blob") or facets.get("sensitivity") != "public":
                stats["private_withheld"] += len(bad)  # never print private entity names
            else:
                top.update((s, o) for s, _, o, _ in bad)
            if apply:
                # remove_source is True only when the triple itself goes; count tokens retracted.
                for subject, predicate, obj, src in bad:
                    self.triples.remove_source(subject, predicate, obj, src)
                    if links is not None:
                        links.remove_triple(entry_id, subject,
                                            normalize_predicate(predicate, self.triples.predicate_aliases), obj)
                stats["removed"] += len(bad)
        stats["top"] = top.most_common(15)
        return stats

    def _triples_for_sources_like(self, prefix: str) -> List[tuple]:
        """Read-only ``(subject, predicate, object, source)`` rows whose source starts with ``prefix``."""
        conn = sqlite3.connect(f"file:{self.triples.db_path}?mode=ro", uri=True)
        try:
            return conn.execute(
                "SELECT t.subject, t.predicate, t.object, ts.source "
                "FROM triples t JOIN triple_sources ts ON ts.triple_id = t.id "
                "WHERE substr(ts.source, 1, ?) = ?",
                (len(prefix), prefix),
            ).fetchall()
        finally:
            conn.close()

    def clear_paper_triples(self, entry_id: str) -> int:
        """Drop the paper's ``paper:<id>`` source from its triples; a fact
        another source also asserts survives."""
        removed = 0
        for subject, predicate, obj, src in self._triples_for_sources((f"paper:{entry_id}",)):
            if self.triples.remove_source(subject, predicate, obj, src):
                removed += 1
        links = getattr(self, "triple_passages", None)
        if links is not None:
            links.remove_entry(entry_id)
        return removed

    async def _summary_tree(self, entry: KnowledgeEntry):
        """The paper's summary tree, or None when one summarizer call reads
        it whole (or it has no passages to build one from)."""
        passages = getattr(self, "passages", None)
        section = getattr(self, "section_summarizer", None)
        if passages is None or section is None:
            return None
        content_length = len(entry.content or "")
        stored = passages.get_passages(entry.id)
        if len(stored) < 2 or content_length <= self.summarizer.input_chars(content_length):
            return None
        from researcher.summary_tree import build_summary_tree

        return await build_summary_tree(
            stored,
            section,
            reduce_chars=self.summarizer.input_chars(content_length, sections=True),
            slots=self._distill_llm_slots(),
        )

    def _grounded(self, entry: KnowledgeEntry, summary: Any, triples: List[Any]) -> List[Dict[str, Any]]:
        """The extractor triples grounded in the paper's text and summary."""
        from researcher.grounding import ground_triples, summary_texts, vocabulary

        kept, dropped = ground_triples(
            (t for t in triples or [] if isinstance(t, dict)),
            vocabulary(entry.content or "", *summary_texts(summary)),
        )
        if dropped:
            # Counts only: entity names of private documents stay out of logs.
            logger.info("Dropped %d of %d extracted triple(s) for %s as ungrounded",
                        len(dropped), len(dropped) + len(kept), entry.id)
        return kept

    def _set_distill_storing(self, entry_id: str) -> None:
        entry = self.knowledge.get(entry_id)
        if entry is not None:
            entry.metadata = {**(entry.metadata or {}), "distill_storing": True}
            self.knowledge.add(entry)

    def _set_distill_markers(self, entry: Optional[KnowledgeEntry], distilled: bool) -> None:
        """At claim: ``distill_previous`` records that the paper had complete
        output when this run began; a leftover ``distill_storing`` is dropped."""
        if entry is None:
            return
        meta = {k: v for k, v in (entry.metadata or {}).items()
                if k not in ("distill_storing", "distill_previous")}
        if distilled:
            meta["distill_previous"] = "distilled"
        if meta != (entry.metadata or {}):
            entry.metadata = meta
            self.knowledge.add(entry)

    def _set_passage_summaries(self, entry_id: str, summaries: Dict[str, str]) -> None:
        """Make ``summaries`` the paper's passage summaries; clears the rest."""
        passages = getattr(self, "passages", None)
        if passages is None:
            return
        for p in passages.get_passages(entry_id):
            want = summaries.get(p.passage_id)
            if p.summary != want:
                passages.set_summary(p.passage_id, want)

    def _store_distillation(self, entry: KnowledgeEntry, result: DistillResult):
        """Persist distillation results to knowledge + triple stores."""
        self._set_passage_summaries(entry.id, result.passage_summaries)
        # Store summary as Tier 3
        if result.summary:
            metadata = {
                "parent_id": entry.id,
                "url": entry.metadata.get("url", ""),
                "assessments": result.assessments,
            }
            if result.summary_tree is not None:
                metadata["summary_tree"] = result.summary_tree
            if result.summary_fallback:
                metadata["summary_fallback"] = result.summary_fallback
            summary_entry = KnowledgeEntry(
                id=f"{entry.id}_summary",
                tier=Tier.DERIVED,
                title=f"Summary: {entry.title}",
                content=json.dumps(result.summary, indent=2),
                source=entry.id,
                scope="research",
                tags=["summary"],
                status=EntryStatus.DISTILLED,
                metadata=metadata,
            )
            self.knowledge.add(summary_entry)

        from researcher.grounding import summary_texts

        if result.triples:
            # Replace, not add to, the previous run's triples (copied prompt
            # examples among them). No new triples keeps the old ones.
            self.clear_paper_triples(entry.id)
        self.store_paper_triples(
            entry.id, result.triples,
            source_texts=(entry.content or "", *summary_texts(result.summary)),
        )

        # Mark original entry as distilled — the terminal, persisted state.
        self.knowledge.set_status(entry.id, EntryStatus.DISTILLED)

        # Self-catalog: publish the abstract-tier index card now that a
        # summary + per-project assessments exist. Best-effort — the paper
        # is already durably DISTILLED above; a catalog hiccup must not
        # surface as a distill failure.
        self._catalog_upsert_paper(entry, result)

        # Digest is post-persist bookkeeping: the paper is already DISTILLED with
        # its summary/triples stored, so a digest failure must not surface as a
        # distillation failure (distill()'s guard would otherwise flip the row
        # back to FAILED). Best-effort.
        try:
            self.digest.record(
                summary=f"Distilled paper: {entry.title} — {len(result.triples)} triples extracted",
                source="pipeline",
                audience="research",
                tags=["distilled"],
                metadata={
                    "entry_id": entry.id,
                    "triple_count": len(result.triples),
                    "projects_assessed": list(result.assessments.keys()),
                },
            )
        except Exception:
            logger.warning("digest.record failed for %s (entry already distilled)",
                           entry.id, exc_info=True)

    def _catalog_upsert_paper(self, entry: KnowledgeEntry, result: "DistillResult") -> None:
        """Publish a distilled paper's index card to the SelfCatalog (best-effort).

        ``getattr(self, "catalog", None)`` rather than ``self.catalog``: some
        tests construct a ``ResearchPipeline`` via ``__new__`` (bypassing
        ``__init__``) to exercise a single method in isolation, so the
        attribute may not exist at all — that must degrade to a no-op, not
        an AttributeError, same as a real pipeline with catalog disabled.

        Clears any existing row for this ``entry.id`` first (via
        ``_catalog_delete``) before upserting the new one: ``upsert``'s
        primary key is ``(project, source, record_id)``, so a paper whose
        highest-scoring project changed between distills (``distill_paper``
        has no guard against re-running an already-DISTILLED entry) would
        otherwise leave the OLD project's row behind as an orphaned
        duplicate — corrupting ``catalog_query``/``catalog_stats`` counts
        (codex P1).
        """
        catalog = getattr(self, "catalog", None)
        if catalog is None:
            return
        try:
            threshold = float(self.config.get("relevance_threshold", 0.3))
            record = paper_index_record(entry, result, threshold, source=catalog.source)
            if record is not None:
                self._catalog_delete(entry.id)
                catalog.upsert(record)
        except Exception:
            logger.warning("self_catalog upsert failed for paper %s", entry.id, exc_info=True)

    def _catalog_upsert_idea(self, entry: KnowledgeEntry) -> None:
        """Publish an ingested idea's index card to the SelfCatalog (best-effort).

        See ``_catalog_upsert_paper`` for why this reads via ``getattr`` and
        clears any existing row first (ideas always catalog under the same
        fixed "research" project, so this is belt-and-suspenders today, but
        keeps the two completion paths symmetric and safe against a future
        idea-scoring change).
        """
        catalog = getattr(self, "catalog", None)
        if catalog is None:
            return
        try:
            record = idea_index_record(entry, source=catalog.source)
            if record is not None:
                self._catalog_delete(entry.id)
                catalog.upsert(record)
        except Exception:
            logger.warning("self_catalog upsert failed for idea %s", entry.id, exc_info=True)

    def sync_passages(self, entry: KnowledgeEntry) -> None:
        """Split a stored paper into passages and sync them (best-effort).

        Same ``getattr`` convention as ``_catalog_upsert_paper`` for
        ``__new__``-built test pipelines. A failure leaves the paper stored
        without (or with stale) passages; ``backfill_passages`` repairs it.
        """
        passages = getattr(self, "passages", None)
        if passages is None:
            return
        from researcher.passages import split_passages

        try:
            passages.sync_passages(entry.id, split_passages(entry.content or ""))
        except sqlite3.Error:
            logger.warning("passage sync failed for %s", entry.id, exc_info=True)

    def backfill_passages(self, *, force: bool = False, limit: Optional[int] = None) -> Dict[str, Any]:
        """Split stored papers that have no passages yet (all papers with ``force``).

        Re-syncing an already-split paper is safe: ``sync_passages`` keeps
        every unchanged passage's id. Bodies are read one paper at a time.
        """
        from researcher.passages import split_passages

        stats = {"papers": 0, "skipped": 0, "passages": 0, "minted": 0, "orphaned": 0}
        for meta in self.knowledge.get_by_tier(Tier.IMPORTED, content=False):
            if limit is not None and stats["papers"] >= limit:
                break
            if not is_paper_entry(meta):
                continue
            if not force and self.passages.get_passages(meta.id, 0, 1):
                stats["skipped"] += 1
                continue
            entry = self.knowledge.get(meta.id)
            if entry is None:
                continue
            result = self.passages.sync_passages(entry.id, split_passages(entry.content or ""))
            stats["papers"] += 1
            stats["passages"] += len(result.passage_ids)
            stats["minted"] += result.minted
            stats["orphaned"] += len(result.orphaned)
        return stats

    def _catalog_delete(self, entry_id: str) -> None:
        """Remove ALL of an entry's index cards from the SelfCatalog (best-effort).

        Called from ``strike()`` (a struck paper/idea leaves the corpus
        entirely — its catalog card must not keep surfacing via
        ``catalog_query``/``catalog_search`` even though ``catalog_fetch``
        already reports it "not found") AND from ``_catalog_upsert_paper``
        (clearing any prior row before writing the new one — see there for
        why). ``SelfCatalog.delete`` needs the record's ``project``, which
        isn't tracked anywhere else on the pipeline side — look it up via
        an ``all_projects`` query on ``record_id`` first.

        Deletes EVERY matching row, not just one: ``upsert``'s primary key
        is ``(project, source, record_id)``, so a paper re-distilled after
        its highest-scoring project changed (``distill_paper`` has no
        status guard against re-running an already-DISTILLED entry) would
        otherwise leave the OLD project's row behind as an orphaned
        duplicate — ``catalog_query``/``catalog_stats`` would then
        double-count that paper, and (pre-fix) ``strike()``'s `limit=1`
        lookup only ever cleared one of the two rows (codex P1).
        """
        catalog = getattr(self, "catalog", None)
        if catalog is None:
            return
        try:
            found = catalog.query(
                "", filters={"record_id": entry_id}, scope="all_projects", limit=100
            )
            rows = found.get("rows") or []
            for row in rows:
                catalog.delete(row["project"], entry_id)
        except Exception:
            logger.warning("self_catalog delete failed for %s", entry_id, exc_info=True)

    def backfill_self_catalog(self) -> Dict[str, int]:
        """One-time (idempotent) catalog backfill for a pre-existing corpus.

        codex P1: the two `_catalog_upsert_*` completion-path hooks only
        fire for FUTURE ingest/distill calls — on an upgrade against an
        already-populated ``researcher.db``, every pre-existing paper/idea
        would otherwise stay invisible to ``catalog_query``/``catalog_search``
        (and to the startup ``register_source(record_count=...)``) until it
        happened to be re-distilled or re-ingested.

        Walks every Tier.IMPORTED entry once: a distilled paper's summary +
        assessments are reconstructed from its stored ``<id>_summary``
        sibling entry (the same data ``_store_distillation`` originally
        wrote) into a `paper_index_record`; an idea gets an
        `idea_index_record` directly. Already-cataloged entries (checked
        via an ``all_projects`` ``record_id`` query) are skipped, so
        re-running this after the corpus is caught up is cheap — safe to
        call from an operator skill on demand, or repeatedly, rather than
        unconditionally on every process start (this walks the WHOLE
        knowledge store, and the production db this ran against during
        development was 93MB — unbounded startup work against a live db
        the deployed agent is also reading/writing is exactly the class of
        near-miss this repo's own conventions warn about).
        """
        catalog = getattr(self, "catalog", None)
        stats = {"papers": 0, "ideas": 0, "skipped": 0, "errors": 0}
        if catalog is None:
            return stats
        threshold = float(self.config.get("relevance_threshold", 0.3))
        for entry in self.knowledge.get_by_tier(Tier.IMPORTED):
            try:
                existing = catalog.query(
                    "", filters={"record_id": entry.id}, scope="all_projects", limit=1
                )
                if existing.get("rows"):
                    stats["skipped"] += 1
                    continue
                tags = entry.tags or []
                record = None
                if "paper" in tags:
                    if entry.status != EntryStatus.DISTILLED:
                        continue
                    summary_entry = self.knowledge.get(f"{entry.id}_summary")
                    if summary_entry is None:
                        continue
                    try:
                        summary = json.loads(summary_entry.content)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    meta = summary_entry.metadata if isinstance(summary_entry.metadata, dict) else {}
                    fake_result = SimpleNamespace(
                        summary=summary, assessments=meta.get("assessments", {}) or {}
                    )
                    record = paper_index_record(entry, fake_result, threshold, source=catalog.source)
                    if record is not None:
                        stats["papers"] += 1
                elif "idea" in tags:
                    record = idea_index_record(entry, source=catalog.source)
                    if record is not None:
                        stats["ideas"] += 1
                if record is not None:
                    catalog.upsert(record)
            except Exception:
                logger.warning("self_catalog backfill failed for %s", entry.id, exc_info=True)
                stats["errors"] += 1
        return stats

    def recover_stalled_processing(self) -> int:
        """Requeue papers whose distiller died back to INGESTED so they retry.

        A crash / kill leaves a paper PROCESSING; its distill lock's owner PID is
        no longer running, so any live drainer can detect and reclaim it (bug
        abfe679b). Safe to call ANYTIME — a paper still held by a LIVE owner is
        never touched, so no in-flight distill is disrupted and no work is
        duplicated. No timers.

        A PROCESSING row is an orphan iff it is not currently locked by a live
        owner (dead-owner lock, or — defensively — no lock at all, e.g. a crash
        between claim and the PROCESSING write, or pre-lock data).
        """
        # Sweep any stray dead-owner lock rows (atomic, owner-predicated) — e.g.
        # a lock left behind if a release ever failed. The per-paper claim below
        # is the real recovery gate; this is cheap hygiene.
        self.locks.reclaim_dead()
        count = 0
        for entry in self.knowledge.get_by_status(EntryStatus.PROCESSING, tier=Tier.IMPORTED):
            # Use the atomic claim itself as the gate: it succeeds only if no
            # LIVE owner holds the paper (a dead owner's lock is stolen). Holding
            # the claim means no other drainer can take the paper while we
            # requeue it, so recovery can't race a concurrent distill (codex).
            if not self.locks.claim(entry.id):
                continue
            try:
                # Re-read under the claim: the previous owner may have FINISHED
                # (DISTILLED) and released between our PROCESSING scan and the
                # claim — in that case leave it alone, don't scrub a good result.
                fresh = self.knowledge.get(entry.id)
                if fresh is None or fresh.status != EntryStatus.PROCESSING:
                    continue
                # Genuine orphan. A re-distill that had complete output when it
                # began (``distill_previous``) and died before storing
                # (no ``distill_storing``) keeps that output. Anything else may
                # hold PARTIAL artifacts (some paper:<id> triples / a summary),
                # including orphans from before these marks existed: clear them
                # so the retry starts clean.
                meta = fresh.metadata or {}
                markers = ("distill_storing", "distill_previous")
                if any(k in meta for k in markers):
                    fresh.metadata = {k: v for k, v in meta.items() if k not in markers}
                    self.knowledge.add(fresh)
                if meta.get("distill_previous") == "distilled" and not meta.get("distill_storing"):
                    # A re-distill killed before storing: its output is complete.
                    self.knowledge.set_status(entry.id, EntryStatus.DISTILLED)
                    count += 1
                    continue
                self._clear_distillation_artifacts(entry.id)
                self.knowledge.set_status(entry.id, EntryStatus.INGESTED)
                count += 1
            finally:
                self.locks.release(entry.id)
        if count:
            logger.info("Recovered %d orphaned PROCESSING paper(s) -> INGESTED", count)
        return count

    def _clear_distillation_artifacts(self, entry_id: str) -> Dict[str, int]:
        """Remove a paper's distillation OUTPUTS (summary + its triple
        provenance), keeping the paper entry itself so it can re-distill.

        Mirrors the summary/triple removal in ``strike`` but does not delete the
        paper. ``remove_source`` drops only this paper's ``paper:<id>`` /
        ``idea:<id>`` token, so a fact another source also asserts survives.
        """
        removed = {"summary": 0, "triples": 0}
        summary_id = f"{entry_id}_summary"
        if self.knowledge.get(summary_id):
            self.knowledge.remove(summary_id)
            removed["summary"] = 1
        self._set_passage_summaries(entry_id, {})
        links = getattr(self, "triple_passages", None)
        if links is not None:
            links.remove_entry(entry_id)
        # Find exactly this paper's triples via a READ-ONLY query on the
        # triple_sources side-table. TripleStore.get() is NOT read-only — it bumps
        # access_count and commits per row — so scanning it here would rewrite the
        # whole table and skew decay on every recovery. remove_source drops only
        # our token, so a fact another source also asserts survives.
        for subject, predicate, obj, src in self._triples_for_sources(
            (f"paper:{entry_id}", f"idea:{entry_id}")
        ):
            if self.triples.remove_source(subject, predicate, obj, src):
                removed["triples"] += 1
        return removed

    def _triples_for_sources(self, sources) -> List[tuple]:
        """Read-only ``(subject, predicate, object, source)`` rows whose source
        token is one of ``sources`` — no ``access_count`` side-effect, indexed
        join, not a full-table scan."""
        sources = [s for s in sources if s]
        if not sources:
            return []
        try:
            conn = sqlite3.connect(f"file:{self.triples.db_path}?mode=ro", uri=True)
        except sqlite3.OperationalError:
            return []
        try:
            placeholders = ",".join("?" * len(sources))
            return conn.execute(
                "SELECT t.subject, t.predicate, t.object, ts.source "
                "FROM triples t JOIN triple_sources ts ON ts.triple_id = t.id "
                f"WHERE ts.source IN ({placeholders})",  # nosec B608 — placeholders only
                sources,
            ).fetchall()
        except sqlite3.OperationalError:
            return []  # triple_sources absent (pre-migration) — nothing to clear
        finally:
            conn.close()

    async def distill_all_pending(self) -> List[DistillResult]:
        """Find and distill all papers that haven't been processed yet."""
        # Reclaim papers orphaned by a dead distiller first, so this path drains
        # them too — safe because recovery skips live-locked papers (abfe679b).
        self.recover_stalled_processing()
        results = []
        for entry in self.distill_queue():
            result = await self.distill(entry.id)
            results.append(result)
        return results

    def strike(self, entry_id: str, requested_by: str = "") -> Dict[str, Any]:
        """Remove a paper, its summary, and its triples. Allows fresh re-import.

        Args:
            entry_id: The paper's entry ID.
            requested_by: Self-reported requester for the digest, if supplied.

        Returns:
            Dict with removal counts, the title and the stored URL.
        """
        removed = {"paper": False, "summary": False, "triples": 0}

        entry = self.knowledge.get(entry_id)
        if not entry:
            return {"error": f"Entry {entry_id} not found", **removed}

        title = entry.title
        url = entry.metadata.get("url") or ""

        # Remove summary (Tier 3)
        summary_id = f"{entry_id}_summary"
        if self.knowledge.get(summary_id):
            self.knowledge.remove(summary_id)
            removed["summary"] = True

        # Retract this entry's provenance from its triples — papers tag
        # ``paper:<id>`` and ideas/blogs tag ``idea:<id>``. ``remove_source``
        # drops only our token and deletes the triple solely when no other
        # contributor remains, so a fact another paper/blog also asserts
        # survives the strike (bug_khonliang-researcher_a905176b).
        #
        # Find this entry's triples via the READ-ONLY ``_triples_for_sources``
        # helper rather than ``self.triples.get(limit=10000)``: ``get()`` bumps
        # access_count and commits per row (rewriting the table + skewing decay)
        # and caps at 10k, so provenance on triples past the first page was never
        # struck (fr_khonliang-researcher_c59b1692). Counts are unchanged: the
        # helper may yield a triple once per token, but ``remove_source`` returns
        # True only when it DELETES the triple (its last source), so a both-token
        # triple increments the count exactly once — same as the old break-on-
        # first loop and as ``_clear_distillation_artifacts`` (the PR #62 recovery
        # path). Only the finding mechanism changes.
        for subject, predicate, obj, src in self._triples_for_sources(
            (f"paper:{entry_id}", f"idea:{entry_id}")
        ):
            if self.triples.remove_source(subject, predicate, obj, src):
                removed["triples"] += 1

        # Remove the paper itself, and its passages
        self.knowledge.remove(entry_id)
        removed["paper"] = True
        passages = getattr(self, "passages", None)
        if passages is not None:
            removed["passages"] = passages.remove_passages(entry_id)
        links = getattr(self, "triple_passages", None)
        if links is not None:
            links.remove_entry(entry_id)

        # Self-catalog: drop the index card too, so a struck paper stops
        # surfacing via catalog_query/catalog_search (best-effort — see
        # _catalog_delete).
        self._catalog_delete(entry_id)

        # Remove EVERY URL-index alias pointing at this entry, not just the
        # canonical metadata url. ingest_paper indexes an entry under several
        # keys (canonical url, raw url, original_url, arxiv-abs); deleting only
        # one left the others dangling at the now-removed id, so a re-import via
        # an alias short-circuited to the stale id (bug_researcher_73b28040).
        for key in [k for k, v in self._url_index.items() if v == entry_id]:
            del self._url_index[key]

        # A re-import of the same canonical URL reuses the entry ID.
        try:
            IngestWatcherStore.clear_entry_dedupe(self.knowledge.db_path, entry_id)
        except sqlite3.Error:
            logger.warning("Could not clear ingest watcher dedupe for %s", entry_id, exc_info=True)

        summary = f"Struck paper: {title} ({removed['triples']} triples removed)"
        if requested_by:
            summary += f" by {requested_by}"
        self.digest.record(
            summary=summary,
            source="pipeline",
            audience="research",
            tags=["strike"],
        )

        logger.info(
            "Struck %s: paper=%s, summary=%s, triples=%d",
            entry_id, removed["paper"], removed["summary"], removed["triples"],
        )
        return {"title": title, "url": url, **removed}

    # ------------------------------------------------------------------
    # Idea ingestor
    # ------------------------------------------------------------------

    async def ingest_idea(self, text: str, source_label: str = "", *, sensitivity: str = "public",
                          source_blob: str | None = None) -> str:
        """Parse informal text into claims + queries, store as Tier 2 idea.

        Returns the idea entry_id.
        """
        parsed = await self.idea_parser.handle(text)
        if not parsed.get("success"):
            raise RuntimeError(f"Idea parsing failed: {parsed.get('error', 'unknown')}")

        entry_id = hashlib.sha256(text.encode()).hexdigest()[:16]
        # Re-ingesting the same text rewrites the same id: keep its paper links
        # so a rerun (e.g. `idea full`) does not drop earlier research.
        previous = self.knowledge.get(entry_id)
        papers_linked = list((previous.metadata or {}).get("papers_linked") or []) if previous else []
        if previous is not None:
            if previous.metadata.get("sensitivity") != "public":
                sensitivity = "private"
            source_blob = previous.metadata.get("source_blob") or previous.metadata.get("blob_id") or source_blob
        # Backfill a real title from the body when the parser returns none —
        # otherwise blogs landed as the literal "Untitled idea"
        # (bug_khonliang-researcher_4acd9bbd). The source_label is appended as a
        # suffix, except when nothing was derivable: then the label IS the best
        # title, so use it bare rather than "Untitled idea (label)" or
        # "label (label)".
        base_title = derive_idea_title(text, parsed.get("title"))
        if source_label:
            title = source_label if base_title == "Untitled idea" else f"{base_title} ({source_label})"
        else:
            title = base_title

        claims = parsed.get("claims", []) or []
        # research_idea reads metadata.search_queries to drive the search. Some
        # idea-parser outputs put the query per-claim (claim.search_query) and
        # leave the top-level search_queries list empty, which silently broke
        # the ingest_idea -> research_idea handoff (bug_developer_609eecb0 /
        # dog_912b9f0d). Union both shapes, order-preserving + deduped, so the
        # queries are never lost regardless of where the parser placed them.
        search_queries: list = []
        for q in parsed.get("search_queries", []) or []:
            if isinstance(q, str) and q.strip() and q.strip() not in search_queries:
                search_queries.append(q.strip())
        for claim in claims:
            if isinstance(claim, dict):
                q = claim.get("search_query")
                if isinstance(q, str) and q.strip() and q.strip() not in search_queries:
                    search_queries.append(q.strip())

        entry = KnowledgeEntry(
            id=entry_id,
            tier=Tier.IMPORTED,
            title=title,
            content=text,
            source=source_label or "idea",
            scope="research",
            tags=["idea"],
            status=EntryStatus.INGESTED,
            metadata={
                "source_type": parsed.get("source_type", "freeform"),
                "sensitivity": sensitivity,
                **({"source_blob": source_blob} if source_blob else {}),
                "claims": claims,
                "search_queries": search_queries,
                "keywords": parsed.get("keywords", []),
                **({"papers_linked": papers_linked} if papers_linked else {}),
            },
        )
        self.knowledge.add(entry)

        # Extract triples so ideas / blogs contribute to the concept graph
        # (previously they landed with 0 triples and never reached the graph —
        # bug_khonliang-researcher_4acd9bbd). Blogs are lower-certainty than
        # peer-reviewed papers, so the extracted confidences are scaled down by
        # ``idea_confidence_factor`` (see ``_extract_idea_triples``); the graph
        # already weights by confidence, so blogs rank below papers for free.
        triple_count = await self._extract_idea_triples(entry_id, text)

        # Self-catalog: publish the idea's index card now that it's durably
        # stored (best-effort — see _catalog_upsert_idea).
        self._catalog_upsert_idea(entry)

        self.digest.record(
            summary=(
                f"Ingested idea: {title} — {len(claims)} claims, "
                f"{len(search_queries)} queries, {triple_count} triples"
            ),
            source="pipeline",
            audience="research",
            tags=["idea", "ingested"],
            metadata={"entry_id": entry_id, "triple_count": triple_count},
        )

        logger.info(
            "Ingested idea %s: %s (%d triples)", entry_id, title, triple_count
        )
        return entry_id

    def _idea_confidence_factor(self) -> float:
        """Per-source certainty scaling for idea/blog triples (vs papers).

        Blogs and informal notes are lower-certainty than peer-reviewed
        papers, so their extracted triples enter the concept graph with a
        down-scaled confidence. Configurable via ``idea_confidence_factor``
        (default 0.6); clamped to [0, 1] and fail-safe on bad config.
        """
        try:
            factor = float(self.config.get("idea_confidence_factor", 0.6))
        except (TypeError, ValueError):
            factor = 0.6
        return max(0.0, min(1.0, factor))

    async def _extract_idea_triples(self, entry_id: str, text: str) -> int:
        """Extract triples from idea/blog text and store them, source-tagged.

        Mirrors the extraction half of :meth:`distill` but runs the extractor
        directly on the body (ideas have no summary step) and tags triples
        ``source="idea:<id>"`` with confidence scaled by
        :meth:`_idea_confidence_factor`. Returns the number stored. Never
        raises — a parser/LLM hiccup must not fail the ingest.
        """
        try:
            resp = await self.extractor.handle(text[:_IDEA_EXTRACT_MAX_CHARS])
        except Exception:
            logger.exception("Idea triple extraction failed for %s", entry_id)
            return 0
        if not resp.get("success"):
            return 0

        factor = self._idea_confidence_factor()
        stored = 0
        for triple in resp.get("triples", []) or []:
            if not (isinstance(triple, dict) and triple.get("subject") and triple.get("object")):
                continue
            subject = triple["subject"]
            predicate = triple.get("predicate", "related_to")
            obj = triple["object"]
            # TripleStore.add() unions sources per SPO and keeps max() confidence
            # (a905176b), so a blog repeating a paper's triple adds an
            # ``idea:<id>`` source alongside the paper's without stealing it or
            # downgrading confidence — and strike() removes only our source.
            try:
                base = float(triple.get("confidence", 0.7))
            except (TypeError, ValueError):
                base = 0.7
            self.triples.add(
                subject=subject,
                predicate=predicate,
                obj=obj,
                confidence=max(0.0, min(1.0, base * factor)),
                source=f"idea:{entry_id}",
            )
            stored += 1
        return stored

    def _link_to_idea(self, idea_id: str, paper_ids: List[str]) -> List[str]:
        """Append ``paper_ids`` to the idea's ``papers_linked``; tag each paper.

        Order-preserving and idempotent: earlier links are kept (a second
        research_idea run must not drop the first run's papers), duplicates are
        dropped, and a paper already tagged is not re-tagged. Re-reads the idea
        and writes it back with no await in between, so links added by a
        concurrent research_idea / link_paper_to_idea in this process are
        merged, not lost. Separate processes sharing the DB can still race;
        closing that needs an atomic KnowledgeStore metadata update.
        Returns the idea's full link list.
        """
        idea = self.knowledge.get(idea_id)
        if idea is None:  # struck while research_idea was fetching
            return []
        linked = list(dict.fromkeys([*(idea.metadata.get("papers_linked") or []), *paper_ids]))
        tag = f"idea:{idea_id}"
        for pid in paper_ids:
            paper = self.knowledge.get(pid)
            if paper and tag not in (paper.tags or []):
                paper.tags = [*(paper.tags or []), tag]
                self.knowledge.add(paper)
        idea.metadata["papers_linked"] = linked
        self.knowledge.add(idea)
        return linked

    def _stored_entry_for(self, url: str) -> Optional[str]:
        """Entry id of a stored paper ``url`` resolves to, without any network.

        Covers the raw URL plus the DOI and source-canonical aliases
        ingest_paper indexes (e.g. an arXiv PDF link for a paper stored under
        its abs URL). A malformed URL resolves to nothing.
        """
        eid = self._url_index.get(url)
        if eid:
            return eid
        try:
            doi = extract_doi(url)
            if doi:
                return self._url_index.get(f"https://doi.org/{doi}")
            source = match_source(
                url, disabled_adapters(_fetcher_cfg(getattr(self, "config", None)).get("adapters"))
            )
        except ValueError:  # urlparse rejects e.g. "https://[broken"
            return None
        return self._url_index.get(source.canonical_url) if source else None

    def link_papers_to_idea(self, idea_id: str, refs: List[str]) -> Dict[str, Any]:
        """Link stored papers to an idea so brief_idea reads them.

        ``refs`` are paper entry ids or URLs already in the store (no fetch:
        ingest unknown URLs with fetch_paper first). Returns ``linked`` (newly
        linked ids), ``already`` (ids linked before), ``missing`` (refs that
        resolve to no stored paper), or ``error`` when the idea is unknown.
        """
        idea = self.knowledge.get(idea_id)
        if not idea or "claims" not in (idea.metadata or {}):
            return {"error": f"Idea {idea_id} not found"}

        already_linked = set(idea.metadata.get("papers_linked") or [])
        resolved: List[str] = []
        missing: List[str] = []
        for ref in refs:
            pid = ref if self.knowledge.get(ref) else self._stored_entry_for(ref)
            paper = self.knowledge.get(pid) if pid else None
            # Only stored papers (incl. ingest_file's file:// ones): not ideas,
            # repos, briefs, or derived summaries.
            if not paper or paper.tier != Tier.IMPORTED or not is_paper_entry(paper):
                missing.append(ref)
            elif pid not in resolved:
                resolved.append(pid)

        self._link_to_idea(idea_id, resolved)
        return {
            "linked": [pid for pid in resolved if pid not in already_linked],
            "already": [pid for pid in resolved if pid in already_linked],
            "missing": missing,
        }

    async def research_idea(
        self, idea_id: str, max_papers: int = 10, auto_distill: bool = True
    ) -> Dict[str, Any]:
        """Search for papers backing an idea's claims, fetch and optionally distill.

        Search hits already in the store are linked without a fetch; new hits
        are fetched (up to ``max_papers``) and linked. Links are appended to
        the idea's ``papers_linked``, never replacing earlier ones.

        Returns stats: queries_run, papers_found, papers_new, papers_existing,
        papers_linked (total on the idea), papers_distilled, papers_distilling
        (linked papers another distill owns right now), fetch_failures,
        distill_failures (list of ``{"entry_id", "reason"}``).
        """
        from researcher.search_engines import search_papers

        entry = self.knowledge.get(idea_id)
        if not entry:
            return {"error": f"Idea {idea_id} not found"}

        queries = entry.metadata.get("search_queries", [])
        if not queries:
            return {"error": "No search queries in idea metadata"}

        stats: Dict[str, Any] = {
            "queries_run": 0,
            "papers_found": 0,
            "papers_new": 0,
            "papers_existing": 0,
            "papers_linked": 0,
            "papers_distilled": 0,
            "papers_distilling": 0,
            "fetch_failures": 0,
            "distill_failures": [],
        }
        seen_urls: list = []  # ordered: search rank decides who gets the fetch budget
        hit_ids: list = []

        # Search all queries in parallel. Floor the per-query budget at 1:
        # integer division yields 0 when the queries outnumber max_papers,
        # which would search every query for zero papers and find nothing
        # (bug_researcher_b5597e90).
        per_query = max(1, max_papers // max(len(queries), 1))
        search_tasks = [search_papers(q, max_results=per_query) for q in queries]
        search_results = await asyncio.gather(*search_tasks, return_exceptions=True)

        for i, results in enumerate(search_results):
            stats["queries_run"] += 1
            if isinstance(results, Exception):
                logger.warning("Search failed for query %d: %s", i, results)
                continue
            for r in results:
                if r.url in seen_urls:
                    continue
                seen_urls.append(r.url)
                stats["papers_found"] += 1

        # Link hits already in the store without a fetch; fetch the rest. The
        # max_papers budget caps fetches only. ingest_paper can still resolve a
        # fetched page to a stored paper (title/page-DOI match), so a hit it
        # maps to an id that existed before counts as existing, not new.
        known_ids = set(self._url_index.values())
        for url in seen_urls:
            eid = self._stored_entry_for(url)
            if eid is None:
                if stats["papers_new"] >= max_papers:
                    continue
                try:
                    eid = await self.ingest_paper(url)
                except Exception as e:
                    logger.warning("Failed to fetch %s: %s", url, e)
                    stats["fetch_failures"] += 1
                    continue
                if not eid:
                    stats["fetch_failures"] += 1
                    continue
            if eid in hit_ids:
                continue
            hit_ids.append(eid)
            if eid in known_ids:
                stats["papers_existing"] += 1
            else:
                stats["papers_new"] += 1

        linked = self._link_to_idea(idea_id, hit_ids)
        stats["papers_linked"] = len(linked)

        # Distill every linked paper still waiting (new hits, and stored or
        # hand-fetched papers never distilled) so brief_idea can read them.
        # Linked papers whose distill already failed are reported, not
        # retried here: the distill queue owns retry/backoff.
        for eid in linked:
            paper = self.knowledge.get(eid)
            if not paper:
                continue
            if paper.status == EntryStatus.FAILED:
                reason = (paper.metadata or {}).get("last_distill_error") or "distill failed"
                stats["distill_failures"].append({"entry_id": eid, "reason": reason})
            elif paper.status == EntryStatus.PROCESSING:
                stats["papers_distilling"] += 1
            elif auto_distill and paper.status == EntryStatus.INGESTED:
                result = await self.distill(eid)
                if result.success:
                    stats["papers_distilled"] += 1
                elif result.skipped:
                    stats["papers_distilling"] += 1
                else:
                    reason = result.error or "distill failed"
                    stats["distill_failures"].append({"entry_id": eid, "reason": reason})

        self.knowledge.set_status(idea_id, EntryStatus.DISTILLED)

        self.digest.record(
            summary=(
                f"Researched idea: {entry.title} — {stats['papers_new']} new, "
                f"{stats['papers_existing']} existing, {stats['papers_distilled']} distilled, "
                f"{len(stats['distill_failures'])} distill failures"
            ),
            source="pipeline",
            audience="research",
            tags=["idea", "researched"],
            metadata={"idea_id": idea_id, **stats},
        )

        return stats

    async def brief_idea(self, idea_id: str) -> str:
        """Synthesize a brief evaluating an idea's claims against found literature."""
        from researcher.synthesizer import Synthesizer

        entry = self.knowledge.get(idea_id)
        if not entry:
            return f"Idea {idea_id} not found."

        claims = entry.metadata.get("claims", [])
        paper_ids = entry.metadata.get("papers_linked", [])

        # Gather distilled summaries for linked papers
        summaries = []
        for pid in paper_ids:
            summary_entry = self.knowledge.get(f"{pid}_summary")
            if summary_entry:
                try:
                    summaries.append(json.loads(summary_entry.content))
                except json.JSONDecodeError:
                    pass

        if not summaries:
            if paper_ids:
                return (
                    f"{len(paper_ids)} papers linked to idea {idea_id}, none distilled yet. "
                    "Run distill_paper on them; failed ones retry via the distill queue."
                )
            return (
                f"No papers linked to idea {idea_id}. Run research_idea, "
                "or link_paper_to_idea for papers already in the store."
            )

        synth = Synthesizer(self.knowledge, self.triples, self.pool, self.relevance)
        result = await synth.idea_brief(entry.content, claims, summaries)

        if result.success:
            # Store as Tier 3
            brief_entry = KnowledgeEntry(
                id=f"{idea_id}_brief",
                tier=Tier.DERIVED,
                title=f"Brief: {entry.title}",
                content=result.content,
                source=idea_id,
                scope="research",
                tags=["brief", "idea"],
                status=EntryStatus.DISTILLED,
                metadata={"idea_id": idea_id, "paper_count": result.paper_count},
            )
            self.knowledge.add(brief_entry)

            self.digest.record(
                summary=f"Briefed idea: {entry.title} — {result.paper_count} papers analyzed",
                source="pipeline",
                audience="research",
                tags=["idea", "briefed"],
                metadata={"idea_id": idea_id},
            )

        return result.content if result.success else f"Brief generation failed: {result.content}"

    # ------------------------------------------------------------------
    # Concept graph freshness
    # ------------------------------------------------------------------

    def concept_map_freshness(self) -> Dict[str, Any]:
        """Cheap signal: is the concept graph current relative to distilled papers?

        Consumers (e.g. developer's milestone planner) use this to decide
        whether to act on current concept neighborhoods or request a rebuild.
        Does not scan the full corpus — single aggregate queries only.

        Returns:
            fresh: bool — no distilled papers newer than the latest triple
            pending_distilled: int — distilled entries updated after last triple
            last_triple_at: float | None — newest triple updated_at
            last_distilled_at: float | None — newest distilled entry updated_at
            lag_seconds: float | None — now - last_triple_at
            totals: counts of triples and distilled papers
        """
        import sqlite3

        def _ro_conn(path: str) -> sqlite3.Connection:
            return sqlite3.connect(f"file:{path}?mode=ro", uri=True)

        last_triple = 0.0
        total_triples = 0
        t_conn = _ro_conn(self.triples.db_path)
        try:
            row = t_conn.execute(
                "SELECT COUNT(*), MAX(updated_at) FROM triples"
            ).fetchone()
            total_triples = row[0] or 0
            last_triple = row[1] or 0.0
        finally:
            t_conn.close()

        k_conn = _ro_conn(self.knowledge.db_path)
        try:
            row = k_conn.execute(
                "SELECT COUNT(*), MAX(updated_at), "
                "SUM(CASE WHEN updated_at > ? THEN 1 ELSE 0 END) "
                "FROM knowledge WHERE status = ?",
                (last_triple, EntryStatus.DISTILLED),
            ).fetchone()
            total_distilled = row[0] or 0
            last_distilled = row[1] or 0.0
            pending = row[2] or 0
        finally:
            k_conn.close()

        return {
            "fresh": pending == 0,
            "pending_distilled": pending,
            "last_triple_at": last_triple or None,
            "last_distilled_at": last_distilled or None,
            "lag_seconds": (time.time() - last_triple) if last_triple else None,
            "totals": {
                "triples": total_triples,
                "distilled_papers": total_distilled,
            },
        }

    # ------------------------------------------------------------------
    # Synergize
    # ------------------------------------------------------------------

    async def synergize_concepts(
        self, min_score: float = 0.5, max_concepts: int = 10
    ) -> Dict[str, Any]:
        """Find conceptual connections across the corpus. Returns bundles, NOT FRs.

        Generic, domain-agnostic concept bundling. Groups related concepts
        based on shared themes, methods, or complementary findings. The
        caller (developer) decides what to do with the bundles.
        """
        from researcher.synthesizer import Synthesizer

        synth = Synthesizer(self.knowledge, self.triples, self.pool, self.relevance)
        n_samples = self.config.get("synergize_samples", 1)

        result = await synth.synergize_concepts(
            min_score=min_score,
            max_concepts=max_concepts,
            n_samples=n_samples,
        )

        if not result.success:
            return {"error": result.content}

        content = result.content.strip()
        if content.startswith("```"):
            content = "\n".join(content.split("\n")[1:])
        if content.endswith("```"):
            content = "\n".join(content.split("\n")[:-1])

        try:
            bundles = json.loads(content)
        except json.JSONDecodeError:
            return {"error": "LLM returned non-JSON", "raw": result.content}

        return {
            "bundles": bundles,
            "concept_count": len(bundles),
            "paper_count": result.paper_count,
        }

    async def synergize(
        self, min_score: float = 0.5, max_concepts: int = 10
    ) -> Dict[str, Any]:
        """DEPRECATED — FR generation is moving out of researcher.

        Classify concepts and return candidate FR text across the ecosystem.
        Returns parsed JSON with concept classifications and candidate feature
        requests, or raw content if JSON parsing fails. It does not write FRs
        into researcher's knowledge store.

        Researcher is the knowledge layer (ingest, distill, suggest).
        FR generation belongs to the action layer (developer). Consumers
        should migrate to:

        - ``synergize_concepts`` for the concept-bundling half (no FRs)
        - developer's FR-generation pipeline for accepted FR records
        """
        import warnings
        # FutureWarning rather than DeprecationWarning: DeprecationWarning is
        # hidden under Python's default filters in library code, which would
        # defeat the intent of notifying every caller. FutureWarning is shown
        # by default.
        warnings.warn(
            "ResearchPipeline.synergize() is deprecated. Use "
            "synergize_concepts() for concept bundles; FR generation "
            "moves to developer.",
            FutureWarning,
            stacklevel=2,
        )
        from researcher.synthesizer import Synthesizer

        synth = Synthesizer(self.knowledge, self.triples, self.pool, self.relevance)
        projects = self.config.get("projects", {})
        n_samples = self.config.get("synergize_samples", 1)

        result = await synth.synergize(
            projects=projects,
            min_score=min_score,
            max_concepts=max_concepts,
            n_samples=n_samples,
        )

        if not result.success:
            return {"error": result.content, "raw": None}

        # Try to parse JSON from LLM output
        content = result.content.strip()
        # Strip markdown code fences if present
        if content.startswith("```"):
            content = "\n".join(content.split("\n")[1:])
        if content.endswith("```"):
            content = "\n".join(content.split("\n")[:-1])

        try:
            classifications = json.loads(content)
        except json.JSONDecodeError:
            return {"error": "LLM returned non-JSON", "raw": result.content}

        # Researcher no longer writes FRs into its knowledge store. Keep this
        # deprecated method read-only for old callers that still inspect the
        # raw model output, while developer owns accepted FR IDs and lifecycle.
        fr_count = sum(
            len(item.get("feature_requests", []))
            for item in classifications
        )

        self.digest.record(
            summary=f"Synergize: {len(classifications)} concepts classified, {fr_count} candidate FRs returned",
            source="pipeline",
            audience="research",
            tags=["synergize"],
            metadata={
                "concept_count": len(classifications),
                "candidate_fr_count": fr_count,
                "fr_store_owner": "developer",
            },
        )

        return {
            "classifications": classifications,
            "fr_count": fr_count,
            "concept_count": len(classifications),
        }

    async def synergize_compare(
        self, min_score: float = 0.5, max_concepts: int = 10
    ) -> Dict[str, Any]:
        """Run synergize in compare mode: return all candidates with diversity metrics.

        Generates N candidates and returns them all with the model's selection
        and concept overlap statistics for evaluating self-distillation quality.
        """
        from researcher.synthesizer import Synthesizer

        synth = Synthesizer(self.knowledge, self.triples, self.pool, self.relevance)
        projects = self.config.get("projects", {})
        n_samples = self.config.get("synergize_samples", 3)

        result = await synth.synergize(
            projects=projects,
            min_score=min_score,
            max_concepts=max_concepts,
            n_samples=max(n_samples, 2),
            compare=True,
        )

        if not result.success:
            return {"error": result.content}

        # Parse the compare envelope
        content = result.content.strip()
        if content.startswith("```"):
            content = "\n".join(content.split("\n")[1:])
        if content.endswith("```"):
            content = "\n".join(content.split("\n")[:-1])

        try:
            envelope = json.loads(content)
        except json.JSONDecodeError:
            return {"error": "Could not parse compare output", "raw": result.content}

        selected = envelope.get("selected", 1)
        candidates = envelope.get("candidates", [])

        # Parse each candidate and compute diversity metrics
        parsed = []
        all_concepts: list[set] = []
        all_fr_titles: list[set] = []
        for i, raw in enumerate(candidates):
            raw = raw.strip()
            if raw.startswith("```"):
                raw = "\n".join(raw.split("\n")[1:])
            if raw.endswith("```"):
                raw = "\n".join(raw.split("\n")[:-1])
            try:
                items = json.loads(raw)
                concepts = set()
                fr_titles = set()
                for item in items:
                    concept = str(item.get("concept") or "").strip().lower()
                    if concept:
                        concepts.add(concept)
                    for fr in item.get("feature_requests", []):
                        title = str(fr.get("title") or "").strip().lower()
                        if title:
                            fr_titles.add(title)
                all_concepts.append(concepts)
                all_fr_titles.append(fr_titles)
                parsed.append({
                    "candidate": i + 1,
                    "concepts": len(concepts),
                    "frs": len(fr_titles),
                    "valid": True,
                })
            except json.JSONDecodeError:
                all_concepts.append(set())
                all_fr_titles.append(set())
                parsed.append({"candidate": i + 1, "valid": False})

        # Compute global concept and FR overlap across all candidates
        union_concepts = set().union(*all_concepts) if all_concepts else set()
        intersection_concepts = all_concepts[0].copy() if all_concepts else set()
        for s in all_concepts[1:]:
            intersection_concepts &= s

        union_frs = set().union(*all_fr_titles) if all_fr_titles else set()
        intersection_frs = all_fr_titles[0].copy() if all_fr_titles else set()
        for s in all_fr_titles[1:]:
            intersection_frs &= s

        return {
            "selected": selected,
            "n_candidates": len(candidates),
            "candidates": parsed,
            "diversity": {
                "unique_concepts": len(union_concepts),
                "shared_concepts": len(intersection_concepts),
                "concept_overlap": len(intersection_concepts) / max(len(union_concepts), 1),
                "unique_frs": len(union_frs),
                "shared_frs": len(intersection_frs),
                "fr_overlap": len(intersection_frs) / max(len(union_frs), 1),
            },
        }

    # ------------------------------------------------------------------
    # Cross-repo integration scan (FR 33561994, Phase 1 — report only)
    # ------------------------------------------------------------------

    def _repo_capability_gaps(self, repos: Optional[List[str]] = None) -> Dict[str, set]:
        """Per-repo set of *gap* concepts (planned/exploring capabilities).

        A gap is a capability the project tracks as ``planned`` or ``exploring``
        (not ``exists``). Drives the COMPLEMENTARITY signal: repo A implements
        what repo B lists here. Keyed by normalized concept for matching.
        """
        from researcher.cross_repo_scan import normalize_concept

        want = set(repos) if repos else None
        gaps: Dict[str, set] = {}
        for entry in self.knowledge.get_by_tier(Tier.DERIVED):
            tags = entry.tags or []
            if "capability" not in tags:
                continue
            meta = entry.metadata or {}
            status = meta.get("capability_status", "")
            if status not in {"planned", "exploring"}:
                continue
            target = meta.get("target", "")
            if not target or (want is not None and target not in want):
                continue
            # concept metadata field, else the capability title
            concept = str(meta.get("concept") or entry.title or "").strip()
            if not concept:
                continue
            gaps.setdefault(target, set()).add(normalize_concept(concept))
        return gaps

    # Corpus-backed triple source prefixes (what the RESEARCH corpus asserts).
    # Allowlist — not a denylist of non-corpus tokens — so a future non-corpus
    # source kind (github:/scan:/… from repo scans + imports) can't leak into
    # the latent-concept pool as a fake "corpus" concept (codex P1).
    _CORPUS_SOURCE_PREFIXES = ("paper:", "idea:", "blog:")

    @classmethod
    def _is_corpus_source(cls, token: str) -> bool:
        return bool(token) and token.startswith(cls._CORPUS_SOURCE_PREFIXES)

    def _corpus_concept_salience(
        self, min_confidence: float = 0.3
    ) -> Dict[str, Dict[str, Any]]:
        """Repo-independent corpus salience per concept, from the triple graph.

        Returns ``{normalized_concept: {"label", "score", "sources"}}`` where
        ``score`` is the max triple confidence the concept appears with and
        ``sources`` are the contributing corpus source ids (provenance). This is
        the CORPUS signal for latent concepts — grounded in what the research
        corpus asserts, NOT in ``build_project_scores`` (whose targets are the
        projects/repos themselves, so it carries no repo-independent "the corpus
        rates this" dimension — the dead-path bug the latent class had).

        ONLY corpus-backed triples count: a triple contributes only via its
        ``paper:``/``idea:``/``blog:`` source tokens. ``github:``/``scan:``
        triples (written by repo scans + imports) are excluded, so the latent
        report can't surface repo names / import paths / code-scan capabilities
        as if a paper asserted them (codex P1). One triple scan, reused across
        all concepts.

        NOTE: ``TripleStore.get`` bumps ``access_count`` (ecosystem-wide read
        behaviour, same as ``build_project_scores``); we incur it once here.
        """
        from researcher.cross_repo_scan import normalize_concept

        salience: Dict[str, Dict[str, Any]] = {}
        try:
            triples = self.triples.get(min_confidence=min_confidence, limit=5000)
        except Exception:
            return salience
        for t in triples:
            conf = float(getattr(t, "confidence", 0.0) or 0.0)
            # Co-sourced triples carry every contributor in ``sources``;
            # ``source`` is only the primary token (bug a905176b). Keep only the
            # corpus-backed tokens.
            srcs = getattr(t, "sources", None) or ([t.source] if t.source else [])
            corpus_srcs = [s for s in srcs if self._is_corpus_source(s)]
            if not corpus_srcs:
                continue  # non-corpus triple (github:/scan:/…) — not evidence
            for raw in (t.subject, t.object):
                if not raw:
                    continue
                norm = normalize_concept(raw)
                if not norm:
                    continue
                slot = salience.get(norm)
                if slot is None:
                    slot = {"label": raw, "score": conf, "sources": []}
                    salience[norm] = slot
                elif conf > slot["score"]:
                    slot["score"] = conf
                for s in corpus_srcs:
                    if s not in slot["sources"]:
                        slot["sources"].append(s)
        return salience

    def _latent_corpus_concepts(
        self,
        footprints: Dict[str, Dict[str, float]],
        repos: List[str],
        threshold: float,
        limit: int,
        salience: Optional[Dict[str, Dict[str, Any]]] = None,
        corpus_floor: float = 0.3,
    ) -> List[Dict[str, Any]]:
        """Corpus concepts that no target repo uses above threshold.

        Candidate pool + relevance come from the CORPUS (triple salience,
        repo-independent), not from ``build_project_scores``. The footprint is
        used ONLY to exclude concepts a target repo already implements above
        ``threshold`` (the repo-implementation cutoff). Latent salience is gated
        by ``corpus_floor`` — a SEPARATE corpus-confidence floor, NOT
        ``threshold``: raising ``threshold`` to demand stronger per-repo
        evidence must not silently drop otherwise-valid latent concepts whose
        corpus salience sits in ``[corpus_floor, threshold)`` (codex P2).
        """
        from researcher.cross_repo_scan import normalize_concept

        repo_set = set(repos)
        if salience is None:
            salience = self._corpus_concept_salience(min_confidence=corpus_floor)

        # Concepts any target repo already implements (by normalized name), so
        # we can exclude them from the latent pool.
        implemented: set = set()
        for concept, repo_scores in footprints.items():
            in_repo_max = max(
                (s for r, s in repo_scores.items() if r in repo_set),
                default=0.0,
            )
            if in_repo_max >= threshold:
                implemented.add(normalize_concept(concept))

        latent: List[Dict[str, Any]] = []
        for norm, slot in salience.items():
            if slot["score"] < corpus_floor:
                continue
            if norm in implemented:
                continue
            latent.append({
                "concept": slot["label"],
                "score": slot["score"],
                "sources": list(slot["sources"][:5]),
            })
        latent.sort(key=lambda d: -d["score"])
        return latent[:limit]

    def scan_cross_repo_integration(
        self,
        repos: Optional[List[str]] = None,
        *,
        threshold: float = 0.4,
        already_filed: Optional[List[Dict[str, Any]]] = None,
        dismissed: Optional[List[Dict[str, Any]]] = None,
        max_findings: int = 50,
        latent_limit: int = 20,
        corpus_floor: float = 0.3,
    ) -> Dict[str, Any]:
        """On-demand cross-repo integration-opportunity scan (report only).

        Composes existing signals — ``build_project_scores`` (concept footprints),
        capability gaps (planned/exploring), and latent corpus concepts — into a
        classified, deduped, provenance-carrying report across >=2 registered
        repos. NEVER files or promotes anything; developer intake is a separate
        reviewed step.

        Args:
            repos: target repo/project names. Defaults to all registered repos.
            threshold: min concept score for a repo to "implement" a concept.
            already_filed / dismissed: dedup sources (list of dicts carrying
                ``concept`` and optionally ``signal_class``/``repos`` or a
                ``dedup_key``). Callers supply these from developer's FR store /
                a dismissed-candidates record via the bus.
            max_findings: cap on returned findings.
            latent_limit: cap on latent-concept candidates considered.
            corpus_floor: min corpus (triple) confidence for a latent concept —
                independent of ``threshold`` (the repo-implementation cutoff),
                so raising ``threshold`` doesn't silently drop latent findings.
        """
        from khonliang_researcher import build_project_scores

        from researcher.cross_repo_scan import (
            build_report,
            classify_cross_repo_findings,
        )

        # Resolve target repos against the registry.
        registered = [
            r.get("project")
            for r in self.list_evidence_sources()
            if r.get("project")
        ]
        registered_set = set(registered)
        if repos:
            raw_repos = list(repos)
            # Fail fast on unknown/typo/stale names rather than silently
            # comparing against a repo with no footprint/gap data, which would
            # produce misleading latent/complementarity findings (codex P2).
            unknown = [r for r in raw_repos if r not in registered_set]
            if unknown:
                return {
                    "repos": [],
                    "finding_count": 0,
                    "by_class": {},
                    "findings": [],
                    "auto_filed": False,
                    "error": (
                        f"unknown repo(s): {', '.join(sorted(set(unknown)))}; "
                        "register via register_repo before scanning"
                    ),
                }
        else:
            raw_repos = registered
        # De-dup while preserving order — for BOTH the explicit and discovered
        # paths, so repos="researcher,researcher" can't pass the >=2 guard and
        # produce a bogus single-repo "cross-repo" report (codex P3).
        seen: set = set()
        target_repos = [
            r for r in raw_repos if not (r in seen or seen.add(r))
        ]

        if len(target_repos) < 2:
            return {
                "repos": target_repos,
                "finding_count": 0,
                "by_class": {},
                "findings": [],
                "auto_filed": False,
                "error": "need >=2 registered repos to scan for integration opportunities",
            }

        # Per-repo concept footprints: {concept: {repo: score}}. Seed the score
        # floor from the scan threshold so a caller lowering `threshold` below
        # build_project_scores' 0.3 default still sees concepts in the
        # [threshold, 0.3) band (codex P2); never raise it above the default.
        footprints = build_project_scores(
            self.knowledge, self.triples, min_score=min(threshold, 0.3)
        )

        gaps = self._repo_capability_gaps(target_repos)
        latent = self._latent_corpus_concepts(
            footprints, target_repos, threshold, latent_limit,
            corpus_floor=corpus_floor,
        )

        # Dedup gap note: if the caller supplied no dedup sources, flag it so the
        # report is honest that repeated runs can't yet self-suppress.
        dedup_gap_note = ""
        if not already_filed and not dismissed:
            dedup_gap_note = (
                "no already-filed/dismissed candidates supplied; findings are not "
                "deduped against developer's FR store this run"
            )

        findings = classify_cross_repo_findings(
            footprints,
            gaps=gaps,
            latent=latent,
            already_filed=already_filed,
            dismissed=dismissed,
            repos=target_repos,
            threshold=threshold,
            max_findings=max_findings,
        )

        report = build_report(
            findings, repos=target_repos, dedup_gap_note=dedup_gap_note
        )
        self.digest.record(
            summary=(
                f"Cross-repo scan: {report['finding_count']} candidates across "
                f"{len(target_repos)} repos (nothing filed)"
            ),
            source="pipeline",
            audience="research",
            tags=["cross-repo-scan"],
            metadata={
                "repos": target_repos,
                "by_class": report["by_class"],
                "auto_filed": False,
            },
        )
        return report

    _README_CLAIMS_PROMPT = """\
Extract capability claims from the following README. List only concrete, specific \
features that this project claims to implement. Do not list generic descriptions. \
Each capability name should be 3-8 words describing what the project does.

README:
{readme_text}

Respond with JSON only. The "claims" array must contain capabilities found in the README above.
{{"claims": ["capability from readme", ...]}}
"""

    async def _extract_readme_claims(self, readme: str) -> list:
        """Extract capability claims from README text using the extractor model."""
        client = self.pool.get_client("extractor")
        prompt = self._README_CLAIMS_PROMPT.format(readme_text=readme[:2000])
        try:
            raw = await client.generate(
                prompt=prompt,
                system="Extract capabilities. Output only JSON.",
                temperature=0.1,
                max_tokens=1000,
            )
            raw = raw.strip()
            if raw.startswith("```"):
                raw = "\n".join(raw.split("\n")[1:])
            if raw.endswith("```"):
                raw = "\n".join(raw.split("\n")[:-1])
            return json.loads(raw).get("claims", [])
        except Exception:
            return []

    @staticmethod
    def _extract_package_metadata(repo_path: Path) -> Dict[str, Any]:
        """Extract project metadata from package config files."""
        meta: Dict[str, Any] = {
            "project_name": "", "description": "", "dependencies": [],
            "entry_points": [], "mcp_tools": [], "ecosystem": "unknown",
        }

        # pyproject.toml
        pyproject = repo_path / "pyproject.toml"
        if pyproject.exists():
            import tomllib
            try:
                with open(pyproject, "rb") as f:
                    data = tomllib.load(f)
                proj = data.get("project", {})
                meta["project_name"] = proj.get("name", "")
                meta["description"] = proj.get("description", "")
                meta["dependencies"] = [
                    d.split(">")[0].split("<")[0].split("=")[0].split("[")[0].strip()
                    for d in proj.get("dependencies", [])
                ]
                meta["entry_points"] = list(proj.get("scripts", {}).keys())
                meta["ecosystem"] = "python"
            except Exception:
                pass

        # package.json
        pkg_json = repo_path / "package.json"
        if pkg_json.exists():
            try:
                data = json.loads(pkg_json.read_text(errors="replace"))
                meta["project_name"] = meta["project_name"] or data.get("name", "")
                meta["description"] = meta["description"] or data.get("description", "")
                meta["dependencies"] = meta["dependencies"] or list(data.get("dependencies", {}).keys())
                if not meta["entry_points"]:
                    bin_data = data.get("bin", {})
                    if isinstance(bin_data, dict):
                        meta["entry_points"] = list(bin_data.keys())
                    elif isinstance(bin_data, str):
                        package_name = data.get("name", "") or meta["project_name"]
                        meta["entry_points"] = [package_name] if package_name else []
                if meta["ecosystem"] == "unknown":
                    meta["ecosystem"] = "node"
            except (json.JSONDecodeError, Exception):
                pass

        # setup.py fallback
        if meta["ecosystem"] == "unknown":
            setup_py = repo_path / "setup.py"
            if setup_py.exists():
                import re
                meta["ecosystem"] = "python"
                text = setup_py.read_text(errors="replace")[:3000]
                m = re.search(r'name\s*=\s*["\']([^"\']+)', text)
                if m:
                    meta["project_name"] = m.group(1)
                m = re.search(r'description\s*=\s*["\']([^"\']+)', text)
                if m:
                    meta["description"] = m.group(1)

        # MCP config files
        for mcp_file in ["mcp.json", ".mcp", "claude_desktop_config.json"]:
            p = repo_path / mcp_file
            if p.exists():
                try:
                    data = json.loads(p.read_text(errors="replace"))
                    meta["mcp_tools"] = list(data.get("tools", {}).keys())
                except Exception:
                    pass

        return meta

    async def ingest_github_repo(
        self, repo_url: str, label: str = "", depth: str = "readme+code",
        progress_callback: Optional[Callable[..., Awaitable[None]]] = None,
    ) -> Dict[str, Any]:
        """Cleanroom ingest a GitHub repo: clone, AST-scan, store concepts, delete clone.

        Stores distilled capabilities and architecture as concepts — no code is retained.
        depth: "readme" (README only), "readme+code" (AST scan), "full" (README + code + docs)

        ``progress_callback`` (optional, async) is invoked at phase
        boundaries (cloning → ast_scanning → storing). Used by the
        async-job wrapper (``researcher/ingest_jobs.py``) to publish
        ``research.ingest.progress`` bus events. Default ``None``
        keeps the synchronous path zero-cost and backward-compatible.
        Each call passes ``phase`` (str) and ``progress_pct`` (int).

        Failure semantics: ordinary callback exceptions are caught
        and logged but DO NOT propagate (best-effort).
        ``asyncio.CancelledError`` is the one exception that DOES
        propagate — a cancelled callback (e.g. connector
        mid-shutdown) cancels the ingest cleanly so the asyncio
        runtime can finalise the task. Callers that need true
        fire-and-forget should swallow ``CancelledError`` in their
        callback, but the ``ingest_jobs`` wrapper deliberately
        re-raises so the JobRecord lands in ``phase=error``.
        """
        import hashlib
        from researcher.synthesizer import Synthesizer
        from researcher.util import RepoTreeError, async_repo_tree, github_repo_key

        async def _emit(phase: str, progress_pct: int) -> None:
            if progress_callback is None:
                return
            try:
                await progress_callback(phase=phase, progress_pct=progress_pct)
            except asyncio.CancelledError:
                # ``except Exception`` does not catch
                # ``CancelledError`` on Python 3.11+. Re-raise here
                # so the actual cancellation reaches the caller —
                # ``run_ingest_job``'s wrapper records ``phase=error``
                # and finalises the task properly. Without this
                # branch a cancelled callback would still tear down
                # the worker, but as an unswallowed exception
                # rather than as a clean cancel.
                raise
            except Exception:  # pragma: no cover — callback is best-effort
                logger.warning("progress_callback failed at phase=%s", phase, exc_info=True)

        try:
            repo_key = github_repo_key(repo_url)
        except ValueError as e:
            return {"error": str(e)}
        if repo_key is None:
            return {"error": f"Invalid GitHub URL: {repo_url}"}
        entry_id = f"ghrepo_{hashlib.sha256(repo_key.encode()).hexdigest()[:12]}"

        await _emit("cloning", 10)
        try:
            async with async_repo_tree(repo_url, prefix="researcher_gh_") as repo_path:
                # Extract package metadata
                pkg_meta = self._extract_package_metadata(repo_path)
                if not label and pkg_meta["description"]:
                    label = pkg_meta["description"]

                # Read README
                readme = ""
                for name in ["README.md", "readme.md", "README.rst", "README"]:
                    p = repo_path / name
                    if p.exists():
                        readme = p.read_text(errors="replace")[:4000]
                        break

                code_capabilities = []
                readme_claims = []
                imports_from = {}
                architecture = ""

                # Extract README claims via LLM
                if readme:
                    readme_claims = await self._extract_readme_claims(readme)

                if depth in ("readme+code", "full"):
                    await _emit("ast_scanning", 35)
                    # AST scan — same as scan_codebase but on temp dir
                    synth = Synthesizer(self.knowledge, self.triples, self.pool, self.relevance)
                    result = await synth.scan_codebase(
                        project_name=repo_key,
                        repo_path=str(repo_path),
                        description=label or readme[:500],
                        dependencies=", ".join(pkg_meta["dependencies"][:15]),
                    )
                    if result.success:
                        content = result.content.strip()
                        if content.startswith("```"):
                            content = "\n".join(content.split("\n")[1:])
                        if content.endswith("```"):
                            content = "\n".join(content.split("\n")[:-1])
                        try:
                            scan_data = json.loads(content)
                            code_capabilities = scan_data.get("capabilities", [])
                            imports_from = scan_data.get("imports_from", {})
                            architecture = scan_data.get("architecture", "")
                        except json.JSONDecodeError:
                            pass

                # Scan documentation files for full depth
                doc_summary = ""
                if depth == "full":
                    doc_files = []
                    for doc_name in ["ARCHITECTURE.md", "CONTRIBUTING.md", "API.md", "DESIGN.md"]:
                        p = repo_path / doc_name
                        if p.exists():
                            doc_files.append((doc_name, p.read_text(errors="replace")[:3000]))
                    docs_dir = repo_path / "docs"
                    if docs_dir.is_dir():
                        for doc_path in sorted(docs_dir.rglob("*.md"))[:10]:
                            rel = doc_path.relative_to(repo_path)
                            doc_files.append((str(rel), doc_path.read_text(errors="replace")[:2000]))
                    if doc_files:
                        doc_texts = [f"--- {name} ---\n{content}" for name, content in doc_files[:8]]
                        combined = "\n\n".join(doc_texts)[:8000]
                        client = self.pool.get_client("extractor")
                        try:
                            doc_summary = await client.generate(
                                prompt=f"Summarize the key technical decisions, patterns, and capabilities described in these project documents:\n\n{combined}",
                                system="Summarize technical documentation concisely. Focus on architecture, APIs, and design decisions.",
                                temperature=0.1,
                                max_tokens=1000,
                            )
                            doc_summary = doc_summary.strip()
                        except Exception:
                            pass

                # Merge capabilities: code-verified first, then README-only claims.
                # Collapse enumerated README families (e.g. 24x "Language Support
                # for <lang>") so they don't dilute relevance scoring (FR 97eb7550).
                # Code-verified capabilities are left untouched — only the noisier
                # README-derived claims are rolled up.
                code_set = {c.lower() for c in code_capabilities}
                readme_only = collapse_capability_families(
                    [c for c in readme_claims if c.lower() not in code_set]
                )
                capabilities = code_capabilities + readme_only

                # Build concept summary (no code stored)
                summary_parts = [f"GitHub: {repo_key}"]
                if label:
                    summary_parts.append(f"Description: {label}")
                if readme:
                    # Distill README to first paragraph
                    first_para = readme.split("\n\n")[0][:500] if readme else ""
                    summary_parts.append(f"README: {first_para}")
                if capabilities:
                    summary_parts.append(f"Capabilities: {', '.join(capabilities)}")
                if architecture:
                    summary_parts.append(f"Architecture: {architecture}")
                if pkg_meta["entry_points"]:
                    summary_parts.append(f"Entry points: {', '.join(pkg_meta['entry_points'])}")
                if pkg_meta["mcp_tools"]:
                    summary_parts.append(f"MCP tools: {', '.join(pkg_meta['mcp_tools'])}")
                if doc_summary:
                    summary_parts.append(f"Documentation: {doc_summary[:1000]}")

                await _emit("storing", 75)
                # Store as knowledge entry
                entry = KnowledgeEntry(
                    id=entry_id,
                    tier=Tier.DERIVED,
                    title=f"GitHub: {repo_key}",
                    content="\n".join(summary_parts),
                    source=repo_url,
                    # ``scope="research"`` — same scope every other ingest path
                    # uses (papers/ideas/distill) and the one ``Pipeline.search``
                    # queries. A previous ``scope="external"`` value left GitHub
                    # entries in the knowledge table but unreachable via
                    # find_relevant / brief_on, which filter to scope=research
                    # (bug_researcher_0be22a09). The external-origin distinction
                    # is preserved in ``tags`` and ``metadata`` below.
                    scope="research",
                    tags=["github", "external", "concepts"],
                    status=EntryStatus.DISTILLED,
                    metadata={
                        "repo": repo_key,
                        "url": repo_url,
                        "capabilities": capabilities,
                        "code_capabilities": code_capabilities,
                        "readme_claims": readme_claims,
                        "readme_only_claims": readme_only,
                        "imports_from": imports_from,
                        "architecture": architecture,
                        "package": pkg_meta,
                        "doc_summary": doc_summary or None,
                        "depth": depth,
                    },
                )
                self.knowledge.add(entry)

                # Score relevance against configured projects
                scores = await self.score_relevance(entry_id)

                # Store triples — differentiate code-verified vs README claims
                readme_set = {c.lower() for c in readme_claims}
                for cap in code_capabilities:
                    self.triples.add(
                        subject=repo_key,
                        predicate="implements",
                        obj=cap,
                        confidence=0.95 if cap.lower() in readme_set else 0.85,
                        source=f"github:{repo_key}",
                    )
                for claim in readme_only:
                    self.triples.add(
                        subject=repo_key,
                        predicate="claims",
                        obj=claim,
                        confidence=0.6,
                        source=f"github:{repo_key}",
                    )

                self.digest.record(
                    summary=f"Ingested GitHub repo {repo_key}: {len(capabilities)} capabilities extracted",
                    source="pipeline",
                    audience="research",
                    tags=["github", "ingest"],
                    metadata={"repo": repo_key, "cap_count": len(capabilities)},
                )

                return {
                    "repo": repo_key,
                    "entry_id": entry_id,
                    "capabilities": capabilities,
                    "code_capabilities": code_capabilities,
                    "readme_claims": readme_claims,
                    "readme_only_claims": readme_only,
                    "imports_from": imports_from,
                    "architecture": architecture,
                    "depth": depth,
                    "relevance_scores": scores,
                }
        except (FileNotFoundError, RepoTreeError) as e:
            return {"error": str(e)}

    async def scan_codebase(self, project: str) -> Dict[str, Any]:
        """Scan a project's codebase and store discovered capabilities.

        Reads repo from config, extracts capabilities via LLM, stores them
        as 'exists' capability entries in the knowledge store.
        Returns {capabilities, imports_from, stored}.
        """
        from researcher.synthesizer import Synthesizer

        projects = self.config.get("projects", {})
        if project not in projects:
            return {"error": f"Unknown project: {project}"}

        cfg = projects.get(project, {})

        # Check DB registry first, fall back to config
        repo_entry = self.knowledge.get(f"repo_{project}")
        if repo_entry and repo_entry.metadata:
            repo_path = repo_entry.metadata.get("repo_path", "")
        else:
            repo_path = cfg.get("repo", "")
        if not repo_path:
            return {"error": f"No repo path for {project}. Use register_repo() first."}

        synth = Synthesizer(self.knowledge, self.triples, self.pool, self.relevance)
        result = await synth.scan_codebase(
            project_name=project,
            repo_path=repo_path,
            description=cfg.get("description", ""),
            dependencies=", ".join(cfg.get("depends_on", [])),
        )

        if not result.success:
            return {"error": result.content}

        # Parse JSON
        content = result.content.strip()
        if content.startswith("```"):
            content = "\n".join(content.split("\n")[1:])
        if content.endswith("```"):
            content = "\n".join(content.split("\n")[:-1])

        try:
            scan_data = json.loads(content)
        except json.JSONDecodeError:
            return {"error": "LLM returned non-JSON", "raw": result.content}

        # Store capabilities
        import hashlib
        stored = 0
        for cap_name in scan_data.get("capabilities", []):
            cap_id = f"cap_{project}_{hashlib.sha256(cap_name.encode()).hexdigest()[:8]}"
            existing = self.knowledge.get(cap_id)
            if existing:
                continue  # Don't overwrite
            entry = KnowledgeEntry(
                id=cap_id,
                tier=Tier.DERIVED,
                title=cap_name,
                content=f"exists: {cap_name}",
                source="codebase_scan",
                scope="capability",
                tags=["capability", f"cap:{project}", "cap:exists"],
                status=EntryStatus.DISTILLED,
                metadata={
                    "target": project,
                    "concept": cap_name.lower(),
                    "capability_status": "exists",
                    "source": "codebase_scan",
                    "sensitivity": "public",
                },
            )
            self.knowledge.add(entry)
            stored += 1

        # Store cross-dependencies as triples
        for dep_project, usages in scan_data.get("imports_from", {}).items():
            for usage in usages:
                self.triples.add(
                    subject=project,
                    predicate="imports_from",
                    obj=f"{dep_project}:{usage}",
                    confidence=0.9,
                    source=f"scan:{project}",
                )

        self.digest.record(
            summary=f"Scanned {project}: {len(scan_data.get('capabilities', []))} capabilities found, {stored} new stored",
            source="pipeline",
            audience="research",
            tags=["scan", "capabilities"],
            metadata={"project": project, "stored": stored},
        )

        return {
            "capabilities": scan_data.get("capabilities", []),
            "imports_from": scan_data.get("imports_from", {}),
            "stored": stored,
        }

    async def research_from_capabilities(
        self, project: Optional[str] = None, num_queries: int = 5,
        max_results: int = 10,
    ) -> Dict[str, Any]:
        """Generate research queries from scanned capabilities and search for papers.

        Reads stored capabilities, clusters them into search themes via LLM,
        then searches arxiv/semantic scholar for each theme.
        """
        from researcher.synthesizer import Synthesizer
        from researcher.search_engines import search_papers

        # Load capabilities
        caps_by_project: Dict[str, List[str]] = {}
        for entry in self.knowledge.get_by_tier(Tier.DERIVED):
            if not entry.tags or "capability" not in entry.tags:
                continue
            if "cap:exists" not in entry.tags:
                continue
            for tag in entry.tags:
                if tag.startswith("cap:") and tag not in ("cap:exists", "cap:planned"):
                    proj = tag.replace("cap:", "")
                    if project and proj != project:
                        continue
                    caps_by_project.setdefault(proj, []).append(entry.title)

        if not caps_by_project:
            return {"error": f"No capabilities found{f' for {project}' if project else ''}. Run scan_codebase first."}

        synth = Synthesizer(self.knowledge, self.triples, self.pool, self.relevance)
        projects_cfg = self.config.get("projects", {})
        all_results = []

        for proj, caps in caps_by_project.items():
            desc = projects_cfg.get(proj, {}).get("description", "")
            queries = await synth.generate_research_queries(
                project_name=proj,
                capabilities=caps,
                description=desc,
                num_queries=num_queries,
            )

            for q in queries:
                query_str = q.get("query", "")
                if not query_str:
                    continue
                try:
                    results = await search_papers(
                        query_str, max_results=max_results,
                    )
                    all_results.append({
                        "project": proj,
                        "query": query_str,
                        "targets": q.get("targets", ""),
                        "rationale": q.get("rationale", ""),
                        "papers": [
                            {"title": r.title, "url": r.url, "source": r.source}
                            for r in results[:max_results]
                        ],
                    })
                except Exception as e:
                    logger.warning("Search failed for '%s': %s", query_str, e)

        self.digest.record(
            summary=f"Research from capabilities: {len(all_results)} queries across {list(caps_by_project.keys())}",
            source="pipeline",
            audience="research",
            tags=["research", "capabilities"],
        )

        return {"queries": all_results, "project_count": len(caps_by_project)}

    async def evaluate_capability(self, capability_description: str) -> Dict[str, Any]:
        """Evaluate whether a new khonliang capability could improve the researcher.

        Returns parsed JSON assessment or raw content if parsing fails.
        """
        from researcher.synthesizer import Synthesizer

        synth = Synthesizer(self.knowledge, self.triples, self.pool, self.relevance)
        result = await synth.evaluate_capability(capability_description)

        if not result.success:
            return {"error": result.content}

        content = result.content.strip()
        if content.startswith("```"):
            content = "\n".join(content.split("\n")[1:])
        if content.endswith("```"):
            content = "\n".join(content.split("\n")[:-1])

        try:
            evaluation = json.loads(content)
        except json.JSONDecodeError:
            return {"error": "LLM returned non-JSON", "raw": result.content}

        self.digest.record(
            summary=f"Evaluated capability: {evaluation.get('summary', capability_description[:80])}",
            source="pipeline",
            audience="research",
            tags=["evaluate", "capability"],
            metadata={"score": evaluation.get("score", 0), "applicable": evaluation.get("applicable", False)},
        )

        return evaluation

    def get_historical_feature_requests(
        self, target: Optional[str] = None,
        include_archived: bool = True,
    ) -> List[Dict[str, Any]]:
        """Query legacy researcher FR records for historical display/migration.

        Active FR IDs, status, dependencies, milestones, and execution state
        live in developer. This reader exists only to keep old researcher FR
        IDs resolvable while the corpus still contains references to them.
        By default it includes archived/completed records because historical
        and migration callers need the full legacy ID set.
        """
        frs = []
        for entry in self.knowledge.get_by_tier(Tier.DERIVED):
            tags = entry.tags or []
            if "fr" not in tags:
                continue
            status = (entry.metadata or {}).get("fr_status", "open")
            if (
                not include_archived
                and (
                    "fr:archived" in tags
                    or "fr:completed" in tags
                    or status in ("completed", "archived")
                )
            ):
                continue
            if target and f"target:{target}" not in tags:
                continue
            try:
                fr_data = json.loads(entry.content)
            except json.JSONDecodeError:
                fr_data = {"title": entry.title}
            # Valid JSON that isn't an object (a list or scalar) would blow up
            # the ``**fr_data`` spread below with TypeError and abort the whole
            # listing; degrade this one row instead (bug_researcher_571dad81).
            if not isinstance(fr_data, dict):
                fr_data = {"title": entry.title}
            frs.append({
                "id": entry.id,
                "concept": entry.metadata.get("concept", ""),
                "classification": entry.metadata.get("classification", ""),
                "target": entry.metadata.get("target", ""),
                "priority": entry.metadata.get("priority", "medium"),
                "review_verdict": entry.metadata.get("review_verdict", ""),
                "review": entry.metadata.get("review", {}),
                **fr_data,
            })
        return frs

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def search(self, query: str, limit: int = 10) -> List[KnowledgeEntry]:
        """Search papers and summaries."""
        return self.knowledge.search(query, scope="research", limit=limit)

    def get_reading_list(self) -> Dict[str, List[Dict]]:
        """Return papers grouped by status."""
        def _info(entry):
            return {
                "entry_id": entry.id,
                "title": entry.title,
                "url": entry.metadata.get("url", ""),
                "status": entry.status,
                "tags": entry.tags,
            }

        pending = [_info(e) for e in self.knowledge.get_by_status(EntryStatus.INGESTED, tier=Tier.IMPORTED)]
        processing = [_info(e) for e in self.knowledge.get_by_status(EntryStatus.PROCESSING, tier=Tier.IMPORTED)]
        distilled = [_info(e) for e in self.knowledge.get_by_status(EntryStatus.DISTILLED, tier=Tier.IMPORTED)]
        failed = [_info(e) for e in self.knowledge.get_by_status(EntryStatus.FAILED, tier=Tier.IMPORTED)]
        skipped = [_info(e) for e in self.knowledge.get_by_status(EntryStatus.SKIPPED, tier=Tier.IMPORTED)]

        return {"pending": pending + processing, "distilled": distilled, "failed": failed, "skipped": skipped}

    def get_paper_context(self, query: str) -> str:
        """Build prompt context from relevant papers and triples."""
        kb_context = self.knowledge.build_context(
            query, scope="research", max_chars=4000
        )
        triple_context = self.triples.build_context(
            subjects=None, max_triples=15, min_confidence=0.3
        )
        parts = []
        if kb_context:
            parts.append(f"## Relevant Papers\n{kb_context}")
        if triple_context:
            parts.append(f"## Known Relationships\n{triple_context}")
        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # Concept-graph-over-RAG: two-call described-registry consumer
    # ------------------------------------------------------------------

    def _concept_registry(
        self, *, min_confidence: float = 0.5, max_branches: int = 3
    ):
        """Build a DescribedRegistry over this pipeline's concept graph."""
        from researcher.concept_registry import build_concept_registry

        return build_concept_registry(
            self.knowledge,
            self.triples,
            min_confidence=min_confidence,
            max_branches=max_branches,
            passages=getattr(self, "passages", None),
            triple_passages=getattr(self, "triple_passages", None),
        )

    async def concept_index(
        self, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Cheap concept catalog: [{id, description, meta?}].

        The token-small first call of the two-call retrieval contract — the LLM
        scans this, picks the closest concept(s), then issues one batched
        ``concept_expand``. Descriptions are synthesized from each concept's own
        graph relations.

        The index is graph-wide by design in this first cut: the composed lib
        ``build_concept_graph`` builds nodes from all triples (``source_prefix``
        only gates document counts, not the node set), so a scope filter would be
        inert here. Scope-aware indexing needs scope-aware graph construction in
        the lib — deferred to an FR phase.
        """
        registry = self._concept_registry()
        entries = await registry.index(limit=limit)
        return [e.to_dict() for e in entries]

    async def concept_expand(
        self, ids: Sequence[str], depth: int = 1
    ) -> Dict[str, Dict[str, Any]]:
        """Batched nearest-match expansion: {id: {detail, connected}}.

        For each chosen concept id, returns matching KnowledgeStore sections
        (RAG detail) plus connected concepts walked out to ``depth`` via the
        concept graph. Batches over one or more ids in a single call.
        """
        registry = self._concept_registry()
        result = await registry.expand(ids, depth=depth)
        return {k: v.to_dict() for k, v in result.items()}

    # ------------------------------------------------------------------
    # Evidence-source catalog
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_owned_locally(repo_path: str) -> bool:
        if not repo_path:
            return False
        if "://" in repo_path:
            return False
        normalized = os.path.abspath(repo_path)
        return os.path.isabs(normalized) and os.path.exists(normalized)

    def register_evidence_source(
        self,
        project: str,
        repo_path: str,
        *,
        description: str = "",
        depends_on: list[str] | None = None,
        scope: str = "",
        owned_locally: Optional[bool] = None,
        upstream_url: str = "",
        license_name: str = "",
    ) -> str:
        """Register or update an evidence source entry."""
        entry_id = f"repo_{project}"
        deps = list(depends_on or [])
        config_project = self.config.get("projects", {}).get(project, {})
        if owned_locally is None:
            owned_locally = self._infer_owned_locally(repo_path)
        previous = self.knowledge.get(entry_id)
        previous_meta = previous.metadata if previous is not None else {}
        sensitivity = previous_meta.get("sensitivity", "public")

        entry = KnowledgeEntry(
            id=entry_id,
            tier=Tier.DERIVED,
            title=f"Repo: {project}",
            content=description or config_project.get("description", ""),
            source="registry",
            scope="registry",
            tags=["repo", "evidence-source", f"repo:{project}"],
            status=EntryStatus.DISTILLED,
            metadata={
                "project": project,
                "repo_path": repo_path,
                "scope": scope or config_project.get("scope", ""),
                "depends_on": deps or config_project.get("depends_on", []),
                "owned_locally": bool(owned_locally),
                "upstream_url": upstream_url,
                "license": license_name,
                "sensitivity": sensitivity,
            },
        )
        self.knowledge.add(entry)
        return entry_id

    def list_evidence_sources(self, owned_locally: Optional[bool] = None) -> list[dict[str, Any]]:
        """Return registered evidence sources.

        Resolution of the ``owned_locally`` field is three-way:

        - The metadata key is **absent** (legacy rows registered before the
          explicit flag existed) → auto-infer from path existence. This
          preserves back-compat for repos already in the knowledge store.
        - The metadata value is explicitly ``True`` or ``False`` → that
          value is authoritative, even if path existence disagrees. This
          preserves R5's explicit-override intent (an operator can mark a
          locally-cloned mirror as ``owned_locally=False`` and have that
          stick through subsequent listings).

        ``path_exists`` is always derived independently so callers can
        combine them via ``owned_locally or path_exists`` when they want the
        legacy OR-inference behaviour. ``owned_locally_explicit`` surfaces
        whether the stored value was explicitly set vs auto-inferred.
        """
        rows: list[dict[str, Any]] = []
        for entry in self.knowledge.get_by_tier(Tier.DERIVED):
            if "repo" not in (entry.tags or []):
                continue
            meta = entry.metadata or {}
            repo_path = str(meta.get("repo_path", "?"))
            path_exists = self._infer_owned_locally(repo_path)
            raw = meta.get("owned_locally")  # None iff key absent or explicitly None
            if raw is None:
                # Legacy row — no explicit flag was ever stored. Fall back to
                # path-existence inference so pre-R5 data still behaves.
                resolved_owned = path_exists
                owned_explicit = False
            else:
                # Explicit True/False — honour it verbatim (R5 intent).
                resolved_owned = bool(raw)
                owned_explicit = True
            if owned_locally is not None and resolved_owned != owned_locally:
                continue
            rows.append(
                {
                    "project": meta.get("project", "?"),
                    "repo_path": repo_path,
                    "scope": meta.get("scope", "?"),
                    "depends_on": list(meta.get("depends_on", [])),
                    "owned_locally": resolved_owned,
                    "owned_locally_explicit": owned_explicit,
                    "path_exists": path_exists,
                    "upstream_url": meta.get("upstream_url", ""),
                    "license": meta.get("license", ""),
                }
            )
        if rows:
            return rows

        for name, cfg in self.config.get("projects", {}).items():
            repo = cfg.get("repo", "not set")
            inferred_owned = self._infer_owned_locally(str(repo))
            if owned_locally is not None and inferred_owned != owned_locally:
                continue
            rows.append(
                {
                    "project": name,
                    "repo_path": repo,
                    "scope": cfg.get("scope", "?"),
                    "depends_on": list(cfg.get("depends_on", [])),
                    "owned_locally": inferred_owned,
                    # Config-sourced rows never carried an explicit flag; their
                    # ownership is always path-inferred.
                    "owned_locally_explicit": False,
                    "path_exists": inferred_owned,
                    "upstream_url": cfg.get("upstream_url", ""),
                    "license": cfg.get("license", ""),
                }
            )
        return rows

    # ------------------------------------------------------------------
    # Ingest watcher support
    # ------------------------------------------------------------------

    def get_ingest_snapshot(self) -> list[dict[str, Any]]:
        """Return a stable snapshot of ingest/distill state per entry."""
        def _preview(entry_id: str) -> str:
            summary_entry = self.knowledge.get(f"{entry_id}_summary")
            if not summary_entry or not summary_entry.content:
                return ""
            text = summary_entry.content.strip().replace("\n", " ")
            return text[:200]

        rows: list[dict[str, Any]] = []
        for status in (
            EntryStatus.INGESTED,
            EntryStatus.PROCESSING,
            EntryStatus.DISTILLED,
            EntryStatus.FAILED,
            EntryStatus.SKIPPED,
        ):
            for entry in self.knowledge.get_by_status(status, tier=Tier.IMPORTED):
                if not is_paper_entry(entry):
                    # Skip ideas and other non-URL imports — the ingest watcher
                    # only publishes url_* transitions, and non-paper entries
                    # would otherwise emit events with empty URLs and keep the
                    # queue artificially non-drained.
                    continue
                meta = entry.metadata or {}
                rows.append(
                    {
                        "entry_id": entry.id,
                        "url": meta.get("url", ""),
                        "title": entry.title,
                        "status": entry.status,
                        "summary_preview": _preview(entry.id) if entry.status == EntryStatus.DISTILLED else "",
                        "error_message": meta.get("error_message", ""),
                    }
                )
        rows.sort(key=lambda row: row["entry_id"])
        return rows

    # ------------------------------------------------------------------
    # Research-request consumer
    # ------------------------------------------------------------------

    async def consume_research_request(
        self,
        *,
        topic: str,
        audience: str = "",
        branch: str = "",
        priority: str = "medium",
        rationale: str = "",
        suggested_sources: list[str] | None = None,
        max_results: int = 8,
        auto_fetch: bool = False,
        auto_distill: bool = False,
    ) -> dict[str, Any]:
        """Translate a structured research request into searches/fetches."""
        query_parts = [topic.strip()]
        if audience.strip():
            query_parts.append(f"audience {audience.strip()}")
        if branch.strip():
            query_parts.append(f"branch {branch.strip()}")
        query = " ".join(part for part in query_parts if part).strip()
        # Thread suggested_sources through to search_papers so callers who supply
        # engine hints (e.g. ["arxiv", "semantic_scholar"]) actually constrain
        # the search. Unknown engine names are silently dropped by search_papers.
        # Append the *stripped* value — passing " arxiv " through as-is would
        # miss engine registry lookups that key on the bare name.
        engines = [
            stripped
            for s in (suggested_sources or [])
            for stripped in [str(s).strip()]
            if stripped
        ] or None
        results = await search_papers(query, engines=engines, max_results=max_results)
        papers = [
            {
                "title": item.title,
                "url": item.url,
                "source": item.source,
            }
            for item in results
        ]

        ingested: list[str] = []
        failed: list[dict[str, str]] = []
        distilled = 0
        if auto_fetch:
            # Per-paper error isolation: a transient fetch error on one paper
            # in a 20-paper batch must not abort the whole request. Collect
            # failures into ``failed`` and keep going so callers see both the
            # successes and the per-paper errors.
            for paper in papers:
                url = paper["url"]
                try:
                    entry_id = await self.ingest_paper(url)
                    if not entry_id:
                        failed.append(
                            {
                                "url": url,
                                "error_type": "ingest_returned_none",
                                "error": "ingest_paper returned no entry id",
                            }
                        )
                        continue
                    ingested.append(entry_id)
                    if auto_distill:
                        try:
                            result = await self.distill(entry_id)
                            if result.success:
                                distilled += 1
                            elif getattr(result, "skipped", False):
                                # Another live drainer is distilling it — benign,
                                # not a failure (abfe679b).
                                pass
                            else:
                                failed.append(
                                    {
                                        "url": url,
                                        "entry_id": entry_id,
                                        "error_type": "distill_unsuccessful",
                                        "error": "distill returned success=False",
                                    }
                                )
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            logger.exception(
                                "consume_research_request: distill failed for %s (%s)",
                                entry_id,
                                url,
                            )
                            failed.append(
                                {
                                    "url": url,
                                    "entry_id": entry_id,
                                    "error_type": type(exc).__name__,
                                    "error": str(exc),
                                }
                            )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.exception(
                        "consume_research_request: ingest_paper failed for %s",
                        url,
                    )
                    failed.append(
                        {
                            "url": url,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    )

        # Status reflects the mixed outcome:
        #   - ``completed`` when every requested paper landed
        #   - ``partial`` when some succeeded and some failed
        #   - ``failed`` when zero succeeded (and at least one was attempted)
        #   - ``skipped`` when auto_fetch is false (search-only; no ingest work)
        requested = len(papers)
        if not auto_fetch:
            status = "skipped"
        elif not failed and requested:
            status = "completed"
        elif ingested and failed:
            status = "partial"
        elif not ingested and failed:
            status = "failed"
        else:
            # auto_fetch=True but no papers to attempt — treat as completed
            # (the request ran to completion with zero work items).
            status = "completed"

        summary_counts = {
            "requested": requested,
            "ingested": len(ingested),
            "failed": len(failed),
            "distilled": distilled,
        }

        self.digest.record(
            summary=f"Consumed research request: {topic}",
            source="pipeline",
            audience="research",
            tags=["research-request", f"priority:{priority or 'medium'}", f"status:{status}"],
            metadata={
                "topic": topic,
                "audience": audience,
                "branch": branch,
                "rationale": rationale,
                "suggested_sources": list(suggested_sources or []),
                "query": query,
                "results": len(papers),
                "auto_fetch": auto_fetch,
                "auto_distill": auto_distill,
                "ingested": ingested,
                "failed": failed,
                "distilled": distilled,
                "status": status,
                "summary": summary_counts,
            },
        )

        return {
            "query": query,
            "topic": topic,
            "audience": audience,
            "branch": branch,
            "priority": priority,
            "rationale": rationale,
            "papers": papers,
            "ingested_entry_ids": ingested,
            "ingested": ingested,
            "failed": failed,
            "distilled_count": distilled,
            "status": status,
            "summary": summary_counts,
        }


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    path = Path(config_path)
    if not path.exists():
        return {}
    with open(path) as f:
        config = yaml.safe_load(f)
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError("Researcher config must be a mapping")
    # An empty `models:` key loads as None; treat it as "all defaults".
    config["models"] = config.get("models") or {}
    parse_summarizer_models(config["models"])
    parse_model_num_ctx(config.get("model_num_ctx"))
    dispatch_localities(config)
    return config


def _backfill_content_sensitivity(db_path: str) -> None:
    """Classify legacy caller ideas and internal metadata once, at startup."""
    conn = sqlite3.connect(db_path, timeout=30)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("CREATE TABLE IF NOT EXISTS researcher_schema_flags (name TEXT PRIMARY KEY)")
            first_run = conn.execute(
                "INSERT OR IGNORE INTO researcher_schema_flags VALUES ('public_corpus_metadata_v1')"
            ).rowcount
            if first_run:
                conn.execute("""
                    UPDATE knowledge SET metadata = json_set(coalesce(metadata, '{}'), '$.sensitivity', 'public')
                    WHERE json_type(metadata, '$.sensitivity') IS NULL
                      AND json_extract(metadata, '$.source_blob') IS NULL
                      AND json_extract(metadata, '$.blob_id') IS NULL
                      AND (
                          (tier = 2 AND EXISTS (SELECT 1 FROM json_each(tags) WHERE value = 'idea'))
                          OR (scope = 'capability' AND source IN ('capability_tracker', 'codebase_scan'))
                          OR (scope = 'registry' AND source = 'registry' AND id GLOB 'repo_*')
                      )
                """)
    finally:
        conn.close()


def create_pipeline(
    config_path: str = "config.yaml", *, caller: Optional[str] = None
) -> ResearchPipeline:
    """Factory: create a fully wired pipeline from config."""
    config = load_config(config_path)

    # Resolve relative paths against config file's directory so the server
    # works regardless of the caller's cwd.
    config_dir = Path(config_path).resolve().parent

    db_path = config.get("db_path", "data/researcher.db")
    if not Path(db_path).is_absolute():
        db_path = str(config_dir / db_path)
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    # Fail loudly HERE if db_path is misconfigured (bad path, missing
    # directory that couldn't be created, broken filesystem permissions)
    # rather than deferring discovery to whenever some code path first
    # happens to touch the DB. That deferred discovery is exactly what made
    # a genuine misconfiguration indistinguishable from a transient
    # "unable to open database file" outage inside distill()'s pre-LLM
    # guards (codex round 6, bug 706df96b): those guards trust that message
    # as transient-in-practice specifically BECAUSE a bad db_path would
    # already have failed here, at boot, instead of surfacing later.
    # Open-then-close a real connection so sqlite3's own error surfaces
    # directly, rather than reimplementing its file-open logic with
    # os.access (which can't catch every way a path can be unusable — e.g.
    # a component of the path being a file, not a directory). Also exercise
    # WRITE access (codex P2 round 8), not just a read — an existing db file
    # on a read-only mount/filesystem would otherwise pass a read-only
    # "SELECT 1" probe here and only fail later, mid-distill, on the first
    # real write ("attempt to write a readonly database"), which is exactly
    # the deferred-discovery gap this whole guard exists to close.
    #
    # Round-the-trip ``PRAGMA user_version`` (read it, then write the SAME
    # value back) rather than CREATE TABLE + rollback: DDL statements get an
    # implicit commit from Python's sqlite3 module regardless of an explicit
    # ``rollback()`` call afterward (confirmed empirically — a
    # CREATE-TABLE-then-rollback here left the table behind), so that
    # approach would litter every fresh db with a stray ``_boot_write_check``
    # table. Setting ``user_version`` to its own current value writes to the
    # database file header (a real write requiring the same file permissions
    # as any other write) without touching the schema at all — no residue,
    # no reliance on transaction rollback semantics.
    #
    # A generous 30s busy_timeout (codex P2 round 9), not the 5s used
    # elsewhere: this repo's architecture starts multiple independent
    # processes against the SAME db_path (the bus agent, a standalone
    # `researcher.worker`, an MCP-stdio `researcher.server`), so ordinary
    # write contention from a sibling process starting around the same
    # moment is expected, not a misconfiguration — a 5s timeout could
    # false-positive on a slow-but-healthy DB and report a perfectly good
    # path as "not usable at startup". 30s comfortably outlasts any
    # ordinary transaction (milliseconds) while still failing loudly for a
    # GENUINE problem, since a bad path or broken permissions never
    # resolves no matter how long this waits — time-outlasting is what
    # distinguishes contention from misconfiguration here, not a message
    # heuristic. This runs once at boot, so the extra headroom costs
    # nothing on the happy path (the connection returns as soon as the
    # lock is free) and is bounded on the unhappy path.
    try:
        _boot_conn = sqlite3.connect(db_path, timeout=30)
        try:
            _boot_conn.execute("SELECT 1")
            current_version = _boot_conn.execute("PRAGMA user_version").fetchone()[0]
            _boot_conn.execute(f"PRAGMA user_version = {int(current_version)}")
        finally:
            _boot_conn.close()
    except sqlite3.OperationalError as exc:
        raise RuntimeError(
            f"create_pipeline: db_path {db_path!r} is not usable at "
            f"startup ({exc}) — check the path, its parent directory, "
            f"and filesystem permissions before retrying."
        ) from exc

    # Write resolved path back so ResearchPipeline (and any downstream
    # consumer that reads config["db_path"]) sees the absolute version.
    config["db_path"] = db_path

    feeds_opml = config.get("feeds_opml")
    if feeds_opml and not Path(feeds_opml).is_absolute():
        config["feeds_opml"] = str(config_dir / feeds_opml)

    knowledge = KnowledgeStore(db_path)
    _backfill_content_sensitivity(db_path)
    predicate_aliases = config.get("predicate_aliases", {})
    triples = TripleStore(db_path, predicate_aliases=predicate_aliases)
    digest = DigestStore(db_path)

    _models_cfg = config.get("models", {})
    role_model_map = {
        "summarizer": _models_cfg.get("summarizer", "qwen2.5:7b"),
        # Summary-tree section calls (researcher/summary_tree.py).
        "section_summarizer": _models_cfg.get(
            "section_summarizer", _models_cfg.get("summarizer", "qwen2.5:7b")
        ),
        "extractor": _models_cfg.get("extractor", "llama3.2:3b"),
        "assessor": _models_cfg.get("assessor", "llama3.2:3b"),
        "idea_parser": _models_cfg.get("idea_parser", "llama3.2:3b"),
        "reviewer": _models_cfg.get("reviewer", "qwen2.5:32b"),
        # structure()'s hot tier (fr_researcher_d813ad52). Falls back to
        # the summarizer's model when unconfigured — same size class as
        # the other hot-tier roles above.
        "structure": _models_cfg.get("structure", _models_cfg.get("summarizer", "qwen2.5:7b")),
    }
    ollama_url = config.get("ollama_url", "http://localhost:11434")
    model_timeouts = config.get("model_timeouts", {})
    caller = caller or config.get("bus_agent_id") or "researcher-primary"
    pool = ModelPool(
        role_model_map,
        base_url=ollama_url,
        model_timeouts=model_timeouts or None,
        fallback_base_url=config.get("ollama_fallback_url"),
        caller=caller,
        model_num_ctx=config.get("model_num_ctx") or None,
    )

    return ResearchPipeline(
        knowledge=knowledge,
        triples=triples,
        digest=digest,
        pool=pool,
        config=config,
        caller=caller,
    )
