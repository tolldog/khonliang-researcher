"""Prompts packaging, distill fan-out and FAILED-entry retry."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from khonliang.knowledge.store import EntryStatus, KnowledgeEntry, Tier

from researcher.pipeline import create_pipeline
from researcher.roles import PROMPTS_DIR, _load_prompt
from researcher.worker import DistillWorker

REPO = Path(__file__).resolve().parent.parent


def _pipeline(tmp_path, **extra):
    config = {"db_path": str(tmp_path / "researcher.db"), "models": {}, "projects": {}, **extra}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return create_pipeline(str(path))


def _add(pipeline, entry_id, status, metadata=None):
    pipeline.knowledge.add(KnowledgeEntry(
        id=entry_id, tier=Tier.IMPORTED, title=entry_id, content="body",
        scope="research", tags=["paper"], status=status, metadata=metadata or {},
    ))


async def _ok_summary(*a, **k):
    return {"success": True, "summary": {"title": "p"}}


async def _ok_extract(*a, **k):
    return {"success": True, "triples": []}


async def _boom(*a, **k):
    raise RuntimeError("summarizer exploded")


# ---- prompts packaging (bug 69ed8953) ----


def test_built_wheel_ships_every_role_prompt(tmp_path):
    """khonliang-deploy force-reinstalls a regular (non-editable) wheel;
    the prompts must be inside it. Built from a copy so the source tree
    gets no build/ or egg-info artifacts."""
    src = tmp_path / "src"
    src.mkdir()
    shutil.copy(REPO / "pyproject.toml", src)
    shutil.copytree(REPO / "researcher", src / "researcher",
                    ignore=shutil.ignore_patterns("__pycache__"))
    out = tmp_path / "dist"
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
         "-q", "-w", str(out), str(src)],
        check=True,
    )
    [wheel] = out.glob("khonliang_researcher-*.whl")
    names = set(zipfile.ZipFile(wheel).namelist())
    expected = {f"researcher/prompts/{p.name}" for p in PROMPTS_DIR.glob("*.md")}
    assert {"researcher/prompts/summarizer.md", "researcher/prompts/extractor.md",
            "researcher/prompts/assessor.md", "researcher/prompts/idea_parser.md"} <= expected
    assert expected <= names


def test_missing_prompt_fails_loudly():
    with pytest.raises(FileNotFoundError):
        _load_prompt("no-such-role.md")


# ---- distill fan-out (bug 1d853cc4) ----


@pytest.mark.asyncio
async def test_distill_assesses_only_relevant_projects_with_bounded_concurrency(tmp_path):
    projects = {name: {"description": name} for name in ("a", "b", "c", "d", "new")}
    pipeline = _pipeline(
        tmp_path, projects=projects, relevance_threshold=0.5, distill_llm_concurrency=2,
    )
    # "new" has no score (project added after scoring): still assessed.
    _add(pipeline, "p1", EntryStatus.INGESTED,
         {"relevance_scores": {"a": 0.9, "b": 0.5, "c": 0.2, "d": 0.49}})
    in_flight = 0
    peak = 0
    assessed = []

    async def call(kind):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1

    async def extract(*a, **k):
        await call("extract")
        return {"success": True, "triples": []}

    async def assess(message, context=None, **k):
        await call("assess")
        assessed.append(context["project_description"])
        return {"success": True, "assessment": {"score": 1}}

    pipeline.summarizer = SimpleNamespace(handle=_ok_summary)
    pipeline.extractor = SimpleNamespace(handle=extract)
    pipeline.assessor = SimpleNamespace(handle=assess)

    result = await pipeline.distill("p1")

    assert result.success
    assert sorted(assessed) == ["a", "b", "new"]
    assert sorted(result.assessments) == ["a", "b", "new"]
    assert peak == 2


# ---- FAILED entries stay queued (bug 84f741ac) ----


@pytest.mark.asyncio
async def test_failed_distill_is_retried_after_backoff_until_exhausted(tmp_path, monkeypatch):
    pipeline = _pipeline(tmp_path, distill_retry={"max_attempts": 2, "backoff_s": 100})
    _add(pipeline, "p1", EntryStatus.INGESTED)
    clock = [1000.0]
    monkeypatch.setattr("researcher.pipeline.time.time", lambda: clock[0])
    pipeline.summarizer = SimpleNamespace(handle=_boom)

    await pipeline.distill("p1")
    entry = pipeline.knowledge.get("p1")
    assert entry.status == EntryStatus.FAILED
    assert entry.metadata["distill_attempts"] == 1
    assert "summarizer exploded" in entry.metadata["last_distill_error"]
    # In backoff: still counted, not handed out yet.
    assert pipeline.distill_queue() == []
    assert pipeline.distill_queue_counts() == {"pending": 0, "retrying": 1, "failed": 0}

    clock[0] += 100
    assert [e.id for e in pipeline.distill_queue()] == ["p1"]
    worker = DistillWorker(pipeline)
    # The in-process failure cap must not block a due FAILED retry.
    worker._failed_ids["p1"] = worker.max_retries_per_item
    assert worker.get_next().id == "p1"

    await pipeline.distill("p1")
    clock[0] += 10_000
    assert pipeline.distill_queue() == []
    assert pipeline.distill_queue_counts() == {"pending": 0, "retrying": 0, "failed": 1}


@pytest.mark.asyncio
async def test_success_after_failure_resets_retry_budget(tmp_path):
    pipeline = _pipeline(tmp_path)
    _add(pipeline, "p1", EntryStatus.INGESTED)
    pipeline.summarizer = SimpleNamespace(handle=_boom)
    await pipeline.distill("p1")

    pipeline.summarizer = SimpleNamespace(handle=_ok_summary)
    pipeline.extractor = SimpleNamespace(handle=_ok_extract)
    assert (await pipeline.distill("p1")).success

    entry = pipeline.knowledge.get("p1")
    assert entry.status == EntryStatus.DISTILLED
    assert "distill_attempts" not in entry.metadata


def test_legacy_failed_entry_without_record_is_due(tmp_path):
    """Entries that failed before attempts were recorded (prod has some)
    re-enter the queue instead of staying invisible."""
    pipeline = _pipeline(tmp_path)
    _add(pipeline, "old", EntryStatus.FAILED)
    _add(pipeline, "new", EntryStatus.INGESTED)
    assert [e.id for e in pipeline.distill_queue()] == ["new", "old"]
    assert pipeline.distill_queue_counts() == {"pending": 1, "retrying": 1, "failed": 0}
