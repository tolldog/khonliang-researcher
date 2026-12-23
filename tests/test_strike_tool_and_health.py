"""strike_paper MCP tool (delete a bad entry) and health_check with
list-valued models.summarizer_tiers (bug_khonliang-researcher_762a7c77)."""

from __future__ import annotations

import os
import sqlite3
import subprocess
from types import SimpleNamespace

import pytest
import yaml

from khonliang.knowledge.store import EntryStatus, KnowledgeEntry, Tier

from researcher.distill_lock import owner_token_for
from researcher.pipeline import create_pipeline
from researcher.server import create_research_server

URL = "https://ieeexplore.ieee.org/document/10609634"


def _pipeline(tmp_path, models=None):
    config = {"db_path": str(tmp_path / "researcher.db"), "models": models or {}, "projects": {}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return create_pipeline(str(path))


def _add_paper_with_summary(pipeline, entry_id="e1"):
    pipeline.knowledge.add(KnowledgeEntry(
        id=entry_id, tier=Tier.IMPORTED, title=URL, content="JavaScript is disabled",
        source=URL, scope="research", tags=["paper"], status=EntryStatus.DISTILLED,
        metadata={"url": URL},
    ))
    pipeline.knowledge.add(KnowledgeEntry(
        id=f"{entry_id}_summary", tier=Tier.DERIVED, title=f"Summary: {URL}",
        content=f"# {URL}\n", scope="research", tags=["summary"],
    ))
    pipeline._url_index[URL] = entry_id


async def _call(mcp, name, args):
    result = await mcp.call_tool(name, args)
    return result[-1]["result"]


@pytest.mark.asyncio
async def test_strike_paper_removes_entry_summary_and_url_alias(tmp_path):
    pipeline = _pipeline(tmp_path)
    _add_paper_with_summary(pipeline)
    mcp = create_research_server(pipeline)

    text = await _call(mcp, "strike_paper", {"entry_id": "e1"})

    assert text.startswith("Struck e1")
    assert "summary removed" in text
    assert pipeline.knowledge.get("e1") is None
    assert pipeline.knowledge.get("e1_summary") is None
    assert URL not in pipeline._url_index  # URL can be fetched again
    assert not pipeline.locks.is_locked_live("e1")  # lock released


@pytest.mark.asyncio
async def test_strike_paper_refuses_while_being_distilled(tmp_path):
    pipeline = _pipeline(tmp_path)
    _add_paper_with_summary(pipeline)
    # A live distiller (this process's owner token) holds the paper's lock.
    conn = sqlite3.connect(str(tmp_path / "researcher.db"))
    conn.execute(
        "INSERT INTO distill_locks (paper_id, owner, claimed_at) VALUES (?, ?, 0)",
        ("e1", owner_token_for(os.getpid())),
    )
    conn.commit()
    conn.close()
    mcp = create_research_server(pipeline)

    text = await _call(mcp, "strike_paper", {"entry_id": "e1"})

    assert "being distilled" in text
    assert pipeline.knowledge.get("e1") is not None
    assert pipeline.knowledge.get("e1_summary") is not None


@pytest.mark.asyncio
async def test_strike_during_relevance_filter_does_not_resurrect(tmp_path, monkeypatch):
    """The worker's relevance filter awaits embeddings without the distill
    lock; a strike landing in that await must stay struck."""
    import asyncio

    from researcher.worker import DistillWorker

    pipeline = _pipeline(tmp_path)
    _add_paper_with_summary(pipeline)
    pipeline.knowledge.set_status("e1", EntryStatus.INGESTED)
    mcp = create_research_server(pipeline)
    in_filter = asyncio.Event()
    struck = asyncio.Event()

    async def slow_is_relevant(title, content):
        in_filter.set()
        await struck.wait()
        return True, {"p": 0.9}

    monkeypatch.setattr(pipeline.relevance, "is_relevant", slow_is_relevant)
    distilled = []

    async def fake_distill(entry_id):
        distilled.append(entry_id)
        raise AssertionError("distill must not run for a struck paper")

    monkeypatch.setattr(pipeline, "distill", fake_distill)
    worker = DistillWorker(pipeline)
    entry = pipeline.knowledge.get("e1")

    task = asyncio.create_task(worker.process_item(entry))
    await in_filter.wait()
    assert (await _call(mcp, "strike_paper", {"entry_id": "e1"})).startswith("Struck e1")
    struck.set()
    await task

    assert pipeline.knowledge.get("e1") is None
    assert distilled == []


@pytest.mark.asyncio
async def test_distill_of_entry_struck_after_read_stores_nothing(tmp_path, monkeypatch):
    """Cross-process case: distill read the entry, then it was struck before
    the PROCESSING flip. distill must stop, release the lock, store nothing."""
    pipeline = _pipeline(tmp_path)
    _add_paper_with_summary(pipeline)
    pipeline.knowledge.remove("e1_summary")
    real_claim = pipeline.locks.claim

    def claim_after_strike(entry_id):
        pipeline.knowledge.remove(entry_id)  # another process struck it
        return real_claim(entry_id)

    monkeypatch.setattr(pipeline.locks, "claim", claim_after_strike)

    async def no_summarize(*a, **k):
        raise AssertionError("must not summarize a struck paper")

    monkeypatch.setattr(pipeline.summarizer, "handle", no_summarize)
    result = await pipeline.distill("e1")

    assert result.title == "NOT FOUND"
    assert not result.success
    assert pipeline.knowledge.get("e1") is None
    assert pipeline.knowledge.get("e1_summary") is None
    assert not pipeline.locks.is_locked_live("e1")


@pytest.mark.asyncio
async def test_strike_paper_rejects_summary_ids(tmp_path):
    pipeline = _pipeline(tmp_path)
    _add_paper_with_summary(pipeline)
    text = await _call(create_research_server(pipeline), "strike_paper", {"entry_id": "e1_summary"})
    assert "not a stored paper" in text
    assert pipeline.knowledge.get("e1_summary") is not None


@pytest.mark.asyncio
async def test_strike_paper_unknown_and_blank_ids(tmp_path):
    mcp = create_research_server(_pipeline(tmp_path))
    assert "not found" in await _call(mcp, "strike_paper", {"entry_id": "nope"})
    assert "required" in await _call(mcp, "strike_paper", {"entry_id": "  "})


@pytest.mark.asyncio
async def test_health_check_lists_each_summarizer_tier_model(tmp_path, monkeypatch):
    models = {
        "summarizer": "qwen2.5:7b",
        "summarizer_tiers": [
            {"max_chars": 8000, "model": "qwen2.5:7b", "max_input_chars": 8000},
            {"max_chars": None, "model": "qwen3:14b", "max_input_chars": 16000},
        ],
        "reviewer": "qwen2.5:32b",
    }
    pipeline = _pipeline(tmp_path, models)

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["ollama", "list"]:
            out = "NAME ID SIZE MODIFIED\nqwen2.5:7b a 4.7GB now\nqwen2.5:32b b 19GB now\n"
        else:
            out = "ollama version is 0.40.25"
        return SimpleNamespace(stdout=out, returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    text = await _call(create_research_server(pipeline), "health_check", {})

    assert "models: ERROR" not in text
    assert "summarizer_tiers[0]: qwen2.5:7b [ok]" in text
    assert "summarizer_tiers[1]: qwen3:14b [MISSING]" in text
    assert "reviewer: qwen2.5:32b [ok]" in text  # rows after the list still checked
