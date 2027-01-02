"""Durable re-run batches (fr_khonliang-researcher_fa5a63c8)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from types import SimpleNamespace

import pytest
import yaml
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from khonliang.dispatch_hints import dispatch_hints
from khonliang.knowledge.store import EntryStatus, KnowledgeEntry, Tier
from khonliang_bus import BaseAgent

from researcher import dispatch
from researcher.agent import _extend_with_native_handlers
from researcher.batches import FAILED, OK, BatchItem, Outcome
from researcher.pipeline import create_pipeline
from researcher.server import create_research_server
from researcher.worker import DistillWorker

# Over the zero_triples 1000-char floor, and names what _extractor returns.
BODY = "Hash-RAG uses deep hashing. A uses B. " + "word " * 400
SUMMARY = {"title": "p", "key_findings": ["x"]}


def _pipeline(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(
        {"db_path": str(tmp_path / "researcher.db"), "models": {}, "projects": {}}))
    return create_pipeline(str(path))


def _paper(pipeline, entry_id, body=BODY, summary=True, triples=0,
           status=EntryStatus.DISTILLED, tags=("paper",), metadata=None):
    pipeline.knowledge.add(KnowledgeEntry(
        id=entry_id, tier=Tier.IMPORTED, title=entry_id, content=body,
        scope="research", tags=list(tags), status=status, metadata=metadata or {},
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


@pytest.mark.asyncio
@pytest.mark.parametrize("with_history, expected_est", [(False, 8), (True, 18)])
async def test_worker_and_bus_use_distinct_dispatch_queues(tmp_path, with_history, expected_est):
    batch_entered = asyncio.Event()
    release_batch = asyncio.Event()
    calls = []

    def record(request):
        calls.append((
            request.headers["X-Khonliang-Role"],
            request.headers.get("X-Khonliang-Queue"),
            request.headers.get("X-Khonliang-Job"),
            request.headers.get("X-Khonliang-Est-S"),
        ))

    async def generate(request):
        record(request)
        body = await request.json()
        role = request.headers["X-Khonliang-Role"]
        if role == "extractor":
            if "batch-target" in body["prompt"]:
                batch_entered.set()
                await release_batch.wait()
            result = [{"subject": "A", "predicate": "uses_method", "object": "B"}]
        else:
            result = SUMMARY
        return web.json_response({"response": json.dumps(result)})

    async def embed(request):
        record(request)
        return web.json_response({"embeddings": [[1.0, 0.0]]})

    app = web.Application()
    app.router.add_post("/api/generate", generate)
    app.router.add_post("/api/embed", embed)
    async with TestServer(app) as dispatcher:
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump({
            "db_path": str(tmp_path / "researcher.db"),
            "ollama_url": str(dispatcher.make_url("/")),
            "dispatch_queues": {"ingest": "ingest-priority"},
            "projects": {"project": {"description": "research"}},
        }))
        p = create_pipeline(str(path))
        p.catalog = None  # The optional federation catalog is not part of dispatch routing.
        agent = await asyncio.to_thread(
            BaseAgent.from_mcp, create_research_server(p), agent_type="researcher",
        )
        _extend_with_native_handlers(agent, p)
        worker = DistillWorker(p)
        try:
            if with_history:
                _paper(p, "historical")
                for operation, status, secs in (
                    ("reextract_triples", OK, 12),
                    ("reextract_triples", OK, 24),
                    ("reextract_triples", FAILED, 100),
                    ("distill", OK, 200),
                ):
                    p.batches.create(operation, "ids", {"ids": ["historical"]})
                    p.batches.finish(worker.get_next(), Outcome(status), secs, None, None)
            _paper(p, "batch-target", summary=False, metadata={"sensitivity": "public"})
            p.knowledge.add(KnowledgeEntry(
                id="batch-target_summary", tier=Tier.DERIVED, title="Summary",
                content="batch-target", status=EntryStatus.DISTILLED,
            ))
            batch = p.batches.create("reextract_triples", "ids", {"ids": ["batch-target"]})
            task = asyncio.create_task(worker.process_item(worker.get_next()))
            try:
                await asyncio.wait_for(batch_entered.wait(), timeout=5)
                result = await agent._dispatch_request({
                    "operation": "score_relevance", "args": {"entry_id": "batch-target"},
                })
                assert "project: 1.00" in result["result"]
                assert not task.done()
            finally:
                release_batch.set()
                await task
            assert p.batches.status(batch["id"])["counts"] == {"ok": 1}
            assert calls == [
                ("extractor", "batch", batch["id"], str(expected_est)),
                ("embedder", "default", None, None),
                ("embedder", "default", None, None),
            ]

            calls.clear()
            _paper(p, "fresh", summary=False, status=EntryStatus.INGESTED)
            assert await worker.process_item(worker.get_next())
            assert {"embedder", "summarizer"} <= {role for role, *_ in calls}
            assert all(tags == ["ingest-priority", None, None] for _, *tags in calls)
        finally:
            await agent._http.aclose()
            await p.pool.close_all()


@pytest.mark.asyncio
async def test_submit_local_chat_preserves_hints_and_restores_default(monkeypatch):
    payloads = []

    async def submit(request):
        payloads.append(await request.json())
        return web.json_response({"locality": "gpu_local", "result": {"text": "recognized"}})

    app = web.Application()
    app.router.add_post("/v1/submit", submit)
    async with TestServer(app) as dispatcher, ClientSession() as session:
        monkeypatch.setattr(dispatch, "SUBMIT_URL", dispatcher.make_url("/v1/submit"))
        kwargs = dict(caller="researcher", role="ocr", model="fake", messages=[], timeout_s=5)
        with dispatch_hints(queue="batch", logical_job_id="job-123", est_s=8.5):
            await dispatch.submit_local_chat(session, **kwargs)
        await dispatch.submit_local_chat(session, **kwargs)

    tagged, untagged = payloads
    assert tagged["queue"] == "batch"
    assert tagged["metadata"] == {"role": "ocr", "logical_job_id": "job-123"}
    assert tagged["est_s"] == 8.5
    assert untagged["queue"] == "default"
    assert untagged["metadata"] == {"role": "ocr"}
    assert "est_s" not in untagged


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
