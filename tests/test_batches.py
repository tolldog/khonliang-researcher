"""Durable re-run batches (fr_khonliang-researcher_fa5a63c8)."""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

import pytest
import yaml
from khonliang.knowledge.store import EntryStatus, KnowledgeEntry, Tier

from researcher.batches import BatchItem
from researcher.pipeline import create_pipeline
from researcher.worker import DistillWorker

BODY = "word " * 400  # over the zero_triples 1000-char floor
SUMMARY = {"title": "p", "key_findings": ["x"]}


def _pipeline(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(
        {"db_path": str(tmp_path / "researcher.db"), "models": {}, "projects": {}}))
    return create_pipeline(str(path))


def _paper(pipeline, entry_id, body=BODY, summary=True, triples=0,
           status=EntryStatus.DISTILLED, tags=("paper",)):
    pipeline.knowledge.add(KnowledgeEntry(
        id=entry_id, tier=Tier.IMPORTED, title=entry_id, content=body,
        scope="research", tags=list(tags), status=status, metadata={},
    ))
    if summary:
        pipeline.knowledge.add(KnowledgeEntry(
            id=f"{entry_id}_summary", tier=Tier.DERIVED, title=f"Summary: {entry_id}",
            content=json.dumps(SUMMARY), source=entry_id, scope="research",
            tags=["summary"], status=EntryStatus.DISTILLED, metadata={"parent_id": entry_id},
        ))
    for i in range(triples):
        pipeline.triples.add(subject=f"{entry_id}-s{i}", predicate="related_to",
                             obj="o", confidence=0.8, source=f"paper:{entry_id}")


def _extractor(calls, triples=None, success=True):
    async def handle(message, **k):
        calls.append(message)
        if not success:
            return {"success": False, "error": "model down"}
        return {"success": True, "triples": triples if triples is not None else [
            {"subject": "Hash-RAG", "predicate": "uses_method", "object": "deep hashing"}]}
    return SimpleNamespace(handle=handle)


async def _drain(worker):
    """Run the worker until it has nothing to hand out."""
    ran = []
    while (item := worker.get_next()) is not None:
        ran.append(item)
        await worker.process_item(item)
    return ran


@pytest.mark.asyncio
async def test_zero_triples_reextract_fills_only_matching_papers(tmp_path):
    p = _pipeline(tmp_path)
    _paper(p, "empty")                      # summary, no triples: the target
    _paper(p, "has", triples=2)             # already has triples
    _paper(p, "stub", body="67\n0.7\n")      # fetch failure under min_chars
    _paper(p, "raw", summary=False)          # never summarized
    calls = []
    p.extractor = _extractor(calls)

    batch = p.batches.create("reextract_triples", "zero_triples")
    assert batch["total"] == 1
    await _drain(DistillWorker(p))

    status = p.batches.status(batch["id"])
    assert status["status"] == "done" and status["counts"] == {"ok": 1}
    assert p.batches.triple_count("empty") == 1
    assert p.batches.triple_count("stub") == 0
    # Only the extractor re-ran: the stored summary is the one it read, unchanged.
    assert calls == [json.dumps(SUMMARY)]
    assert json.loads(p.knowledge.get("empty_summary").content) == SUMMARY


@pytest.mark.asyncio
async def test_item_that_no_longer_matches_is_skipped(tmp_path):
    p = _pipeline(tmp_path)
    _paper(p, "a")
    _paper(p, "b")
    calls = []
    p.extractor = _extractor(calls)
    batch = p.batches.create("reextract_triples", "zero_triples")
    # "b" gains triples (e.g. a fresh distill) before the batch reaches it.
    p.triples.add(subject="b", predicate="related_to", obj="o", source="paper:b")

    await _drain(DistillWorker(p))
    status = p.batches.status(batch["id"])
    assert status["counts"] == {"ok": 1, "skipped": 1}
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_restart_resumes_without_redoing_finished_items(tmp_path):
    p = _pipeline(tmp_path)
    for i in range(3):
        _paper(p, f"p{i}")
    calls = []
    p.extractor = _extractor(calls)
    batch = p.batches.create("reextract_triples", "ids", {"ids": ["p0", "p1", "p2"]})
    worker = DistillWorker(p)
    await worker.process_item(worker.get_next())          # p0 done
    claimed = worker.get_next()                            # p1 claimed, then the process dies
    assert claimed.entry_id == "p1"
    with sqlite3.connect(p.knowledge.db_path) as conn:
        conn.execute("UPDATE batch_items SET owner = '20000101-000000.000000_999999' "
                     "WHERE entry_id = 'p1'")

    restarted = _pipeline(tmp_path)                        # same DB, new process state
    restarted.extractor = _extractor(calls)
    ran = await _drain(DistillWorker(restarted))
    assert [i.entry_id for i in ran] == ["p1", "p2"]
    assert len(calls) == 3  # p0, p1 and p2 each extracted once
    status = restarted.batches.status(batch["id"])
    assert status["status"] == "done" and status["counts"] == {"ok": 3}


@pytest.mark.asyncio
async def test_new_ingest_runs_before_batch_items(tmp_path):
    p = _pipeline(tmp_path)
    _paper(p, "old")
    _paper(p, "new", summary=False, status=EntryStatus.INGESTED)
    p.batches.create("reextract_triples", "zero_triples")
    item = DistillWorker(p).get_next()
    assert not isinstance(item, BatchItem) and item.id == "new"


@pytest.mark.asyncio
async def test_pause_resume_cancel(tmp_path):
    p = _pipeline(tmp_path)
    _paper(p, "a")
    _paper(p, "b")
    p.extractor = _extractor([])
    batch = p.batches.create("reextract_triples", "zero_triples")
    worker = DistillWorker(p)

    p.batches.pause(batch["id"])
    assert worker.get_next() is None
    p.batches.resume(batch["id"])
    await worker.process_item(worker.get_next())
    p.batches.cancel(batch["id"])
    assert worker.get_next() is None
    status = p.batches.status(batch["id"])
    assert status["status"] == "cancelled"
    assert status["counts"] == {"ok": 1, "pending": 1}
    with pytest.raises(ValueError):
        p.batches.resume(batch["id"])


@pytest.mark.asyncio
async def test_failed_items_retry(tmp_path):
    p = _pipeline(tmp_path)
    _paper(p, "a")
    _paper(p, "empty-reply")
    p.extractor = _extractor([], success=False)
    batch = p.batches.create("reextract_triples", "zero_triples")
    await _drain(DistillWorker(p))
    status = p.batches.status(batch["id"])
    assert status["status"] == "done" and status["counts"] == {"failed": 2}
    assert {f["error"] for f in status["failed"]} == {"model down"}

    p.extractor = _extractor([])
    p.batches.retry_failed(batch["id"])
    await _drain(DistillWorker(p))
    status = p.batches.status(batch["id"])
    assert status["status"] == "done" and status["counts"] == {"ok": 2}


@pytest.mark.asyncio
async def test_empty_extraction_keeps_existing_triples(tmp_path):
    p = _pipeline(tmp_path)
    _paper(p, "a", triples=3)
    p.extractor = _extractor([], triples=[])
    batch = p.batches.create("reextract_triples", "ids", {"ids": ["a"]})
    await _drain(DistillWorker(p))
    assert p.batches.status(batch["id"])["counts"] == {"failed": 1}
    assert p.batches.triple_count("a") == 3


@pytest.mark.asyncio
async def test_entry_locked_by_live_distill_is_deferred_not_failed(tmp_path):
    p = _pipeline(tmp_path)
    _paper(p, "a")
    p.extractor = _extractor([])
    batch = p.batches.create("reextract_triples", "zero_triples")
    assert p.locks.claim("a")                      # a live distill holds the paper
    worker = DistillWorker(p)
    await worker.process_item(worker.get_next())
    assert worker.get_next() is None               # deferred, not spun on
    with sqlite3.connect(p.knowledge.db_path) as conn:
        status, attempts = conn.execute(
            "SELECT status, attempts FROM batch_items WHERE batch_id = ?", (batch["id"],)
        ).fetchone()
    assert (status, attempts) == ("pending", 0)


def test_selectors(tmp_path):
    p = _pipeline(tmp_path)
    _paper(p, "f", status=EntryStatus.FAILED)
    _paper(p, "linked", tags=("paper", "idea:abc"))
    _paper(p, "plain")
    assert p.batches.select("status", {"status": "failed"}) == ["f"]
    assert p.batches.select("idea", {"idea_id": "abc"}) == ["linked"]
    assert sorted(p.batches.select("summarized_before", {"before": "2999-01-01"})) == [
        "f", "linked", "plain"]
    assert p.batches.select("summarized_before", {"before": "2000-01-01"}) == []
    for bad in (("nope", {}), ("status", {}), ("ids", {"ids": []})):
        with pytest.raises(ValueError):
            p.batches.select(*bad)
    with pytest.raises(ValueError):
        p.batches.create("embed_everything", "ids", {"ids": ["f"]})
