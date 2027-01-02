"""Durable, resumable re-run batches over stored corpus entries.

A batch is an operation (``distill``, ``reextract_triples``, ``reassess``)
applied to the entries a named selector matched when the batch was created.
The matched ids are snapshotted into ``batch_items`` in the researcher DB, so
a batch survives restarts and resumes at its first unfinished item. The
distill worker runs batch items only when its ingest queue is empty, so new
papers are never starved.

Items are idempotent: before an item runs, the selector is re-checked for that
entry, and an entry that no longer matches (e.g. it gained triples since the
batch was created) is recorded as ``skipped``.

Every operation holds the entry's distill lock while it runs, so a batch item
never races a distill of the same paper. A claimed item records its owner
process (the distill-lock owner token); an item left ``running`` by a process
that is gone is put back to ``pending``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from statistics import median
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
)

from khonliang.dispatch_hints import dispatch_hints

from researcher.dispatch import dispatch_queue

if TYPE_CHECKING:  # pragma: no cover
    from researcher.pipeline import ResearchPipeline

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS batches (
    id TEXT PRIMARY KEY,
    operation TEXT NOT NULL,
    selector TEXT NOT NULL,
    params TEXT NOT NULL DEFAULT '{}',
    note TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    total INTEGER NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_items (
    batch_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    entry_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    not_before REAL NOT NULL DEFAULT 0,
    owner TEXT,
    triples_before INTEGER,
    triples_after INTEGER,
    secs REAL,
    error TEXT,
    finished_at REAL,
    PRIMARY KEY (batch_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_batch_items_status ON batch_items(batch_id, status, seq);
"""

# Batch states. ``running`` batches feed the worker; ``paused`` and
# ``cancelled`` ones keep their items but are not drained; ``done`` has no
# pending or running items left.
RUNNING, PAUSED, CANCELLED, DONE = "running", "paused", "cancelled", "done"
# Item states.
PENDING, ACTIVE, OK, FAILED, SKIPPED = "pending", "running", "ok", "failed", "skipped"

# A deferred item (entry locked by a live distill, transient DB error) is
# retried after this many seconds instead of spinning on it.
DEFER_SECS = 60.0
# Progress events go out every this many finished items.
PROGRESS_EVERY = 25

_DEFAULT_EST_S = {"distill": 20.0, "reextract_triples": 8.0, "reassess": 8.0}

_PAPER_HAS_SUMMARY = "EXISTS (SELECT 1 FROM knowledge s WHERE s.id = k.id || '_summary')"


def _zero_triples(params: Dict[str, Any]) -> Tuple[str, list]:
    """Stored papers with a summary but no ``paper:<id>`` triples. Entries under
    ``min_chars`` (default 1000) are skipped: they are fetch failures whose
    distillation only invents triples."""
    return (
        (f"k.tier = 2 AND {_PAPER_HAS_SUMMARY} AND length(k.content) >= ? AND NOT EXISTS "
        "(SELECT 1 FROM triple_sources t WHERE t.source = 'paper:' || k.id)"),
        [int(params.get("min_chars", 1000))],
    )


def _status(params: Dict[str, Any]) -> Tuple[str, list]:
    """Stored papers in one status (``failed``, ``ingested``, ``distilled``...)."""
    status = str(params.get("status") or "").strip().lower()
    if not status:
        raise ValueError("selector 'status' needs params.status")
    return "k.tier = 2 AND k.status = ?", [status]


def _summarized_before(params: Dict[str, Any]) -> Tuple[str, list]:
    """Stored papers whose summary was written before ``params.before``
    (ISO date or datetime, UTC)."""
    raw = str(params.get("before") or "").strip()
    if not raw:
        raise ValueError("selector 'summarized_before' needs params.before (ISO date)")
    when = datetime.fromisoformat(raw)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return (
        ("k.tier = 2 AND EXISTS (SELECT 1 FROM knowledge s WHERE s.id = k.id || '_summary' "
        "AND COALESCE(s.updated_at, s.created_at) < ?)"),
        [when.timestamp()],
    )


def _idea(params: Dict[str, Any]) -> Tuple[str, list]:
    """Stored papers linked to an idea (tagged ``idea:<id>``)."""
    idea_id = str(params.get("idea_id") or "").strip()
    if not idea_id:
        raise ValueError("selector 'idea' needs params.idea_id")
    return (
        "k.tier = 2 AND EXISTS (SELECT 1 FROM json_each(k.tags) WHERE value = ?)",
        [f"idea:{idea_id}"],
    )


def _ids(params: Dict[str, Any]) -> Tuple[str, list]:
    """An explicit list of stored-paper ids (``params.ids``)."""
    ids = [str(i).strip() for i in (params.get("ids") or []) if str(i).strip()]
    if not ids:
        raise ValueError("selector 'ids' needs a non-empty params.ids list")
    return f"k.tier = 2 AND k.id IN ({','.join('?' * len(ids))})", ids


SELECTORS: Dict[str, Callable[[Dict[str, Any]], Tuple[str, list]]] = {
    "zero_triples": _zero_triples,
    "status": _status,
    "summarized_before": _summarized_before,
    "idea": _idea,
    "ids": _ids,
}


@dataclass
class BatchItem:
    """One claimed batch item, handed to the distill worker."""

    batch_id: str
    seq: int
    entry_id: str
    operation: str
    selector: str
    params: Dict[str, Any]

    @property
    def id(self) -> str:  # BaseQueueWorker keys retries/logs on .id
        return f"batch:{self.batch_id}:{self.seq}"

    @property
    def title(self) -> str:
        return f"{self.operation} {self.entry_id} (batch {self.batch_id})"


class Outcome:
    """What an operation did to one entry."""

    __slots__ = ("error", "status")

    def __init__(self, status: str, error: str = ""):
        self.status = status  # OK | FAILED | SKIPPED | "defer"
        self.error = error


DEFER = "defer"
Operation = Callable[["ResearchPipeline", str], Awaitable[Outcome]]


async def _op_distill(pipeline: "ResearchPipeline", entry_id: str) -> Outcome:
    result = await pipeline.distill(entry_id)
    if result.skipped or result.errored:
        return Outcome(DEFER, "entry locked by another drainer" if result.skipped
                       else "transient database error")
    if result.not_found:
        return Outcome(SKIPPED, "entry no longer exists")
    if result.success:
        return Outcome(OK)
    return Outcome(FAILED, result.error or "distillation failed")


async def _op_reextract_triples(pipeline: "ResearchPipeline", entry_id: str) -> Outcome:
    """Re-run only the extractor over the stored summary and replace the
    paper's triples. The summary is not touched."""
    summary = pipeline.knowledge.get(f"{entry_id}_summary")
    if summary is None:
        return Outcome(FAILED, "no summary to extract from")
    resp = await pipeline.extractor.handle(summary.content)
    if not resp.get("success"):
        return Outcome(FAILED, resp.get("error") or "extraction failed")
    from researcher.grounding import ground_triples, summary_texts, vocabulary

    paper = pipeline.knowledge.get(entry_id)
    sources = ((paper.content if paper else "") or "", *summary_texts(summary.content or ""))
    triples, _ = ground_triples(
        (t for t in resp.get("triples") or [] if isinstance(t, dict)), vocabulary(*sources)
    )
    if not triples:
        # Replacing with nothing would wipe whatever the paper had.
        return Outcome(FAILED, "extractor returned no grounded triples")
    pipeline.clear_paper_triples(entry_id)
    pipeline.store_paper_triples(entry_id, triples, source_texts=sources)
    return Outcome(OK)


async def _op_reassess(pipeline: "ResearchPipeline", entry_id: str) -> Outcome:
    """Re-score the paper against the configured projects from its stored
    summary, and republish its catalog card."""
    entry = pipeline.knowledge.get(entry_id)
    summary = pipeline.knowledge.get(f"{entry_id}_summary")
    if entry is None:
        return Outcome(SKIPPED, "entry no longer exists")
    if summary is None:
        return Outcome(FAILED, "no summary to assess")
    assessments = await pipeline.assess_summary(entry, summary.content)
    if assessments is None:
        return Outcome(FAILED, "no project assessment succeeded")
    pipeline.store_assessments(entry, summary, assessments)
    return Outcome(OK)


async def _locked(op: Operation, pipeline: "ResearchPipeline", entry_id: str) -> Outcome:
    """Run ``op`` holding the entry's distill lock (``distill`` takes it itself)."""
    if not pipeline.locks.claim(entry_id):
        return Outcome(DEFER, "entry locked by another drainer")
    try:
        return await op(pipeline, entry_id)
    finally:
        pipeline.locks.release(entry_id)


OPERATIONS: Dict[str, Operation] = {
    "distill": _op_distill,
    "reextract_triples": lambda p, e: _locked(_op_reextract_triples, p, e),
    "reassess": lambda p, e: _locked(_op_reassess, p, e),
}


class BatchStore:
    """Batches and their items in the researcher DB."""

    def __init__(self, db_path: str, owner: str, owner_alive: Callable[[str], bool]):
        """``owner`` tags the items this process claims; ``owner_alive(token)``
        tells whether a claiming process still runs (``DistillLockStore``)."""
        self.db_path = db_path
        self.owner = owner
        self.owner_alive = owner_alive
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """One transaction: committed on success, rolled back on error, always closed."""
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # -- selection -------------------------------------------------------

    @staticmethod
    def _where(selector: str, params: Dict[str, Any]) -> Tuple[str, list]:
        build = SELECTORS.get(selector)
        if build is None:
            raise ValueError(f"unknown selector {selector!r}; one of {sorted(SELECTORS)}")
        return build(params)

    def select(self, selector: str, params: Dict[str, Any]) -> List[str]:
        """Entry ids the selector matches now, smallest first."""
        where, args = self._where(selector, params)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT k.id FROM knowledge k WHERE {where} "  # nosec B608 — fixed fragments
                "ORDER BY length(k.content), k.id",
                args,
            ).fetchall()
        return [r[0] for r in rows]

    def still_matches(self, selector: str, params: Dict[str, Any], entry_id: str) -> bool:
        where, args = self._where(selector, params)
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT 1 FROM knowledge k WHERE {where} AND k.id = ?",  # nosec B608
                [*args, entry_id],
            ).fetchone()
        return row is not None

    def triple_count(self, entry_id: str) -> int:
        with self._connect() as conn:
            return conn.execute(
                "SELECT count(*) FROM triple_sources WHERE source = ?", (f"paper:{entry_id}",)
            ).fetchone()[0]

    # -- lifecycle -------------------------------------------------------

    def create(self, operation: str, selector: str, params: Optional[Dict[str, Any]] = None,
               note: str = "") -> Dict[str, Any]:
        """Snapshot the selector's matches into a new running batch."""
        if operation not in OPERATIONS:
            raise ValueError(f"unknown operation {operation!r}; one of {sorted(OPERATIONS)}")
        params = dict(params or {})
        ids = self.select(selector, params)
        batch_id = uuid.uuid4().hex[:12]
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO batches (id, operation, selector, params, note, status, total, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (batch_id, operation, selector, json.dumps(params), note,
                 RUNNING if ids else DONE, len(ids), now, now),
            )
            conn.executemany(
                "INSERT INTO batch_items (batch_id, seq, entry_id) VALUES (?, ?, ?)",
                [(batch_id, seq, eid) for seq, eid in enumerate(ids, 1)],
            )
        return self.status(batch_id)

    def _set_status(self, batch_id: str, new: str, allowed_from: Tuple[str, ...]) -> Dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT status FROM batches WHERE id = ?", (batch_id,)).fetchone()
            if row is None:
                raise KeyError(batch_id)
            if row["status"] not in allowed_from:
                raise ValueError(f"batch {batch_id} is {row['status']}; cannot set {new}")
            conn.execute("UPDATE batches SET status = ?, updated_at = ? WHERE id = ?",
                         (new, time.time(), batch_id))
        return self.status(batch_id)

    def pause(self, batch_id: str) -> Dict[str, Any]:
        return self._set_status(batch_id, PAUSED, (RUNNING,))

    def resume(self, batch_id: str) -> Dict[str, Any]:
        return self._set_status(batch_id, RUNNING, (PAUSED,))

    def cancel(self, batch_id: str) -> Dict[str, Any]:
        return self._set_status(batch_id, CANCELLED, (RUNNING, PAUSED))

    def retry_failed(self, batch_id: str) -> Dict[str, Any]:
        """Put the batch's failed items back to pending and run it again."""
        with self._connect() as conn:
            row = conn.execute("SELECT status FROM batches WHERE id = ?", (batch_id,)).fetchone()
            if row is None:
                raise KeyError(batch_id)
            if row["status"] == CANCELLED:
                raise ValueError(f"batch {batch_id} is cancelled")
            n = conn.execute(
                "UPDATE batch_items SET status = ?, error = NULL, not_before = 0 "
                "WHERE batch_id = ? AND status = ?",
                (PENDING, batch_id, FAILED),
            ).rowcount
            if n and row["status"] == DONE:
                conn.execute("UPDATE batches SET status = ?, updated_at = ? WHERE id = ?",
                             (RUNNING, time.time(), batch_id))
        return self.status(batch_id)

    # -- worker side -----------------------------------------------------

    def recover(self) -> int:
        """Put items left ``running`` by a process that is gone back to pending,
        without spending an attempt."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT batch_id, seq, owner FROM batch_items WHERE status = ?", (ACTIVE,)
            ).fetchall()
            stale = [r for r in rows if not self.owner_alive(r["owner"] or "")]
            for r in stale:
                conn.execute(
                    "UPDATE batch_items SET status = ?, attempts = attempts - 1, owner = NULL "
                    "WHERE batch_id = ? AND seq = ? AND status = ? AND owner IS ?",
                    (PENDING, r["batch_id"], r["seq"], ACTIVE, r["owner"]),
                )
        return len(stale)

    def claim_next(self) -> Optional[BatchItem]:
        """Claim the next due item of the oldest running batch."""
        now = time.time()
        with self._connect() as conn:
            for _ in range(5):  # another drainer may win the row; try the next
                row = conn.execute(
                    "SELECT i.batch_id, i.seq, i.entry_id, b.operation, b.selector, b.params "
                    "FROM batch_items i JOIN batches b ON b.id = i.batch_id "
                    "WHERE b.status = ? AND i.status = ? AND i.not_before <= ? "
                    "ORDER BY b.created_at, i.seq LIMIT 1",
                    (RUNNING, PENDING, now),
                ).fetchone()
                if row is None:
                    return None
                won = conn.execute(
                    "UPDATE batch_items SET status = ?, attempts = attempts + 1, owner = ? "
                    "WHERE batch_id = ? AND seq = ? AND status = ?",
                    (ACTIVE, self.owner, row["batch_id"], row["seq"], PENDING),
                ).rowcount
                conn.commit()
                if won:
                    return BatchItem(row["batch_id"], row["seq"], row["entry_id"],
                                     row["operation"], row["selector"], json.loads(row["params"]))
        return None

    def pending_count(self) -> int:
        with self._connect() as conn:
            return conn.execute(
                "SELECT count(*) FROM batch_items i JOIN batches b ON b.id = i.batch_id "
                "WHERE b.status = ? AND i.status IN (?, ?)",
                (RUNNING, PENDING, ACTIVE),
            ).fetchone()[0]

    def finish(self, item: BatchItem, outcome: Outcome, secs: float,
               triples_before: Optional[int], triples_after: Optional[int]) -> bool:
        """Record an item's outcome. Returns True when this finished the batch."""
        now = time.time()
        with self._connect() as conn:
            if outcome.status == DEFER:
                conn.execute(
                    "UPDATE batch_items SET status = ?, attempts = attempts - 1, not_before = ?, "
                    "error = ?, owner = NULL WHERE batch_id = ? AND seq = ?",
                    (PENDING, now + DEFER_SECS, outcome.error, item.batch_id, item.seq),
                )
                return False
            conn.execute(
                "UPDATE batch_items SET status = ?, error = ?, secs = ?, finished_at = ?, "
                "triples_before = ?, triples_after = ? WHERE batch_id = ? AND seq = ?",
                (outcome.status, outcome.error or None, round(secs, 2), now,
                 triples_before, triples_after, item.batch_id, item.seq),
            )
            left = conn.execute(
                "SELECT count(*) FROM batch_items WHERE batch_id = ? AND status IN (?, ?)",
                (item.batch_id, PENDING, ACTIVE),
            ).fetchone()[0]
            # A paused/cancelled batch keeps its status even with nothing left.
            finished = conn.execute(
                "UPDATE batches SET status = ?, updated_at = ? WHERE id = ? AND status = ? AND ? = 0",
                (DONE, now, item.batch_id, RUNNING, left),
            ).rowcount
            if not finished:
                conn.execute("UPDATE batches SET updated_at = ? WHERE id = ?", (now, item.batch_id))
        return bool(finished)

    def _estimate_seconds(self, operation: str) -> float:
        with self._connect() as conn:
            history = [
                row[0] for row in conn.execute(
                    "SELECT i.secs FROM batch_items i JOIN batches b ON b.id = i.batch_id "
                    "WHERE b.operation = ? AND i.status = ? AND i.secs > 0 "
                    "ORDER BY i.finished_at DESC, i.batch_id, i.seq LIMIT 21",
                    (operation, OK),
                )
            ]
        return median(history) if history else _DEFAULT_EST_S[operation]

    async def run(self, pipeline: "ResearchPipeline", item: BatchItem) -> Outcome:
        """Run one claimed item and record it; publishes progress/completion."""
        if not self.still_matches(item.selector, item.params, item.entry_id):
            started = time.monotonic()
            outcome = Outcome(SKIPPED, "no longer matches the selector")
            before = after = None
        else:
            before = self.triple_count(item.entry_id)
            estimate = self._estimate_seconds(item.operation)
            started = time.monotonic()
            try:
                with dispatch_hints(
                    queue=dispatch_queue(pipeline.config, "batch"),
                    logical_job_id=item.batch_id,
                    est_s=estimate,
                ):
                    outcome = await OPERATIONS[item.operation](pipeline, item.entry_id)
            except Exception as exc:  # recorded on the item; the batch moves on
                logger.warning("batch %s item %s failed", item.batch_id, item.entry_id,
                               exc_info=True)
                outcome = Outcome(FAILED, f"{type(exc).__name__}: {exc}")
            after = self.triple_count(item.entry_id)
        finished = self.finish(item, outcome, time.monotonic() - started, before, after)
        if outcome.status != DEFER:
            await self._publish(pipeline, item.batch_id, finished)
        return outcome

    async def _publish(self, pipeline: "ResearchPipeline", batch_id: str, finished: bool) -> None:
        publish = getattr(pipeline, "event_publisher", None)
        if publish is None:
            return
        status = self.status(batch_id)
        counts = status["counts"]
        done_items = counts.get(OK, 0) + counts.get(FAILED, 0) + counts.get(SKIPPED, 0)
        if not finished and done_items % PROGRESS_EVERY:
            return
        topic = "research.batch.done" if finished else "research.batch.progress"
        try:
            await publish(topic, {k: status[k] for k in
                                  ("id", "operation", "selector", "status", "total", "counts")})
        except Exception:
            logger.warning("Could not publish %s for batch %s", topic, batch_id, exc_info=True)

    # -- reporting -------------------------------------------------------

    def status(self, batch_id: str, failures: int = 5) -> Dict[str, Any]:
        with self._connect() as conn:
            b = conn.execute("SELECT * FROM batches WHERE id = ?", (batch_id,)).fetchone()
            if b is None:
                raise KeyError(batch_id)
            counts = {r[0]: r[1] for r in conn.execute(
                "SELECT status, count(*) FROM batch_items WHERE batch_id = ? GROUP BY status",
                (batch_id,))}
            avg = conn.execute(
                "SELECT avg(secs) FROM batch_items WHERE batch_id = ? AND status IN (?, ?)",
                (batch_id, OK, FAILED),
            ).fetchone()[0]
            failed = conn.execute(
                "SELECT entry_id, error FROM batch_items WHERE batch_id = ? AND status = ? "
                "ORDER BY seq LIMIT ?",
                (batch_id, FAILED, failures),
            ).fetchall()
        remaining = counts.get(PENDING, 0) + counts.get(ACTIVE, 0)
        return {
            "id": b["id"],
            "operation": b["operation"],
            "selector": b["selector"],
            "params": json.loads(b["params"]),
            "note": b["note"],
            "status": b["status"],
            "total": b["total"],
            "counts": counts,
            "remaining": remaining,
            "eta_secs": round(avg * remaining) if avg and b["status"] == RUNNING else None,
            "failed": [{"entry_id": r["entry_id"], "error": r["error"]} for r in failed],
            "created_at": b["created_at"],
            "updated_at": b["updated_at"],
        }

    def list(self, status: str = "") -> List[Dict[str, Any]]:
        with self._connect() as conn:
            ids = [r[0] for r in conn.execute(
                "SELECT id FROM batches WHERE (? = '' OR status = ?) ORDER BY created_at DESC",
                (status, status))]
        return [self.status(i, failures=0) for i in ids]
