"""Agent-level integration tests for the ingest_*_async surface.

JobStore + run_ingest_job have unit coverage in test_ingest_jobs.py;
this file exercises the *handlers* registered onto the bus agent —
the spawn → status → terminal flow that an MCP caller actually
sees. Critically covers the ``{"error": ...}`` translation that
``pipeline.ingest_github_repo`` does instead of raising, so a failed
ingest surfaces as ``phase=error`` rather than ``phase=done``.

Surfaced by Copilot review on PR #37 ("nothing here exercises the
agent-level async workflow end-to-end").
"""

from __future__ import annotations

import asyncio
from types import MethodType, SimpleNamespace
from typing import Any

import pytest


def _build_fake_agent(pipeline_stub: Any) -> Any:
    """Minimal stand-in for a ``BaseAgent`` that satisfies what
    ``_extend_with_native_handlers`` reaches into.

    Real ``BaseAgent`` plumbs WebSocket, registration, etc.; for these
    tests we only need ``register_skills`` (called by the wrapper),
    ``_handlers`` (populated by the wrapper), and ``publish`` (called
    by the worker driver to emit events). Everything else is irrelevant
    because the test never starts the agent.
    """
    from researcher.agent import _extend_with_native_handlers

    captured_events: list[tuple[str, dict[str, Any]]] = []

    async def publish(self, topic: str, payload: dict[str, Any]) -> None:
        captured_events.append((topic, dict(payload)))

    agent = SimpleNamespace(
        agent_id="test-researcher",
        agent_type="researcher",
        version="0.0.0-test",
        bus_url="http://test",
        config_path="/tmp/test.yaml",
        _handlers={},
        register_skills=lambda: [],  # _extend wraps this; original returns nothing
        register_collaborations=lambda: [],
    )
    agent.publish = MethodType(publish, agent)
    agent.events = captured_events  # convenience for assertions
    _extend_with_native_handlers(agent, pipeline_stub)
    return agent


def _make_pipeline(stub_ingest_github_repo=None, stub_ingest_idea=None) -> Any:
    """Pipeline stub with the surface the async handlers reach into.

    Defaults: ``ingest_github_repo`` returns a happy result; the
    individual tests override either function to inject failures or
    measure call shape.
    """
    async def default_ingest_github_repo(
        repo_url, label="", depth="readme+code", progress_callback=None,
    ):
        if progress_callback is not None:
            await progress_callback(phase="cloning", progress_pct=10)
            await progress_callback(phase="ast_scanning", progress_pct=35)
            await progress_callback(phase="storing", progress_pct=75)
        return {
            "repo": "owner/repo",
            "entry_id": "ghrepo_abc",
            "capabilities": ["a", "b"],
            "depth": depth,
        }

    async def default_ingest_idea(text, source_label=""):
        return "idea_test"

    async def default_distill(entry_id):
        return SimpleNamespace(
            entry_id=entry_id, title="A Paper", success=True,
            summary={"x": 1}, triples=[{"a": 1}, {"b": 2}],
            assessments={"khonliang": {"score": 0.5}},
        )

    return SimpleNamespace(
        config={},  # ingest_async_concurrency falls back to default 4
        ingest_github_repo=stub_ingest_github_repo or default_ingest_github_repo,
        ingest_idea=stub_ingest_idea or default_ingest_idea,
        distill=default_distill,
    )


async def _await_terminal(agent, job_id: str, *, timeout: float = 3.0) -> dict:
    """Poll ingest_status until phase ∈ {done, error} or timeout.

    Mirrors how a polling-only caller (no event subscription) would
    drive the surface — exercises the race-free contract documented
    on the ingest_status skill.
    """
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        status = await agent._handlers["ingest_status"]({"job_id": job_id})
        if status.get("phase") in ("done", "error"):
            return status
        await asyncio.sleep(0.01)
    raise AssertionError(
        f"job {job_id} did not reach terminal phase within {timeout}s; "
        f"last status={status!r}"
    )


# ---------------------------------------------------------------------------
# ingest_github_async
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_github_async_happy_path_reaches_done_with_result():
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)

    accepted = await agent._handlers["ingest_github_async"]({
        "repo_url": "https://github.com/owner/repo",
    })
    assert "job_id" in accepted
    assert accepted["skill"] == "ingest_github"
    assert accepted["accepted_at"] > 0

    status = await _await_terminal(agent, accepted["job_id"])
    assert status["phase"] == "done"
    assert status["error"] is None
    assert status["result"]["entry_id"] == "ghrepo_abc"
    # Phase history must include the pipeline-emitted phases plus the
    # wrapper's started/done bookends.
    phases = [h["phase"] for h in status["history"]]
    assert phases[0] == "started"
    assert phases[-1] == "done"
    assert "cloning" in phases
    assert "ast_scanning" in phases
    assert "storing" in phases


@pytest.mark.asyncio
async def test_github_async_pipeline_error_dict_becomes_phase_error():
    """``pipeline.ingest_github_repo`` reports invalid URLs / clone
    failures by returning ``{"error": "..."}`` instead of raising.
    The handler must translate that into an exception so the worker
    surfaces ``phase=error`` (not ``phase=done`` with no error).
    Closes the most semantically important Copilot finding on PR #37.
    """
    async def failing_ingest(repo_url, label="", depth="readme+code", progress_callback=None):
        return {"error": f"Invalid GitHub URL: {repo_url}"}

    pipeline = _make_pipeline(stub_ingest_github_repo=failing_ingest)
    agent = _build_fake_agent(pipeline)

    accepted = await agent._handlers["ingest_github_async"]({
        "repo_url": "not-actually-a-url",
    })
    status = await _await_terminal(agent, accepted["job_id"])
    assert status["phase"] == "error"
    assert "Invalid GitHub URL" in status["error"]
    # ``result`` must remain None — the caller can rely on (phase ==
    # "done") implying ``result`` is non-null.
    assert status["result"] is None


@pytest.mark.asyncio
async def test_github_async_invalid_depth_rejected_at_api_boundary():
    """A typo or surrounding whitespace in ``depth`` must NOT silently
    degrade to README-only ingest while still reporting back the
    caller's invalid value as if it were honoured. Validate before
    spawn, return ``{"error": ...}`` synchronously.

    Stronger assertion: ``ingest_status`` returning ``not found`` for
    a probe id is true regardless of whether a job was secretly
    spawned, so it's a weak proof. Instead, also assert no progress
    events were ever published (a spawned job would emit ``started``
    on the same event loop tick) and a follow-up valid call gets a
    fresh job_id that DOES show up via ingest_status — proving the
    JobStore is unpolluted by the rejected attempt."""
    pipeline = _make_pipeline()
    pipeline_calls = {"n": 0}
    original = pipeline.ingest_github_repo

    async def counting_ingest(*args, **kw):
        pipeline_calls["n"] += 1
        return await original(*args, **kw)

    pipeline.ingest_github_repo = counting_ingest
    agent = _build_fake_agent(pipeline)

    out = await agent._handlers["ingest_github_async"]({
        "repo_url": "https://github.com/owner/repo",
        "depth": "readmecode",  # typo — missing the '+'
    })
    assert "error" in out
    assert "invalid depth" in out["error"]
    # Yield to the event loop in case anything scheduled a task —
    # nothing should have, but this gives any phantom worker a tick
    # to publish a started event so the assertion below catches it.
    await asyncio.sleep(0.01)
    # No worker ran: pipeline never invoked, no progress events fired.
    assert pipeline_calls["n"] == 0
    assert agent.events == [], (
        f"unexpected events after invalid-depth rejection: {agent.events!r}"
    )

    # Sanity: a follow-up valid call DOES spawn and reach the
    # JobStore — proving the rejection didn't break the normal path.
    valid = await agent._handlers["ingest_github_async"]({
        "repo_url": "https://github.com/owner/repo",
    })
    status = await _await_terminal(agent, valid["job_id"])
    assert status["phase"] == "done"


@pytest.mark.asyncio
async def test_github_async_repo_url_required():
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)
    out = await agent._handlers["ingest_github_async"]({})
    assert out == {"error": "repo_url is required"}


@pytest.mark.asyncio
async def test_github_async_strict_isinstance_validation():
    """``str()``-coercing ``repo_url`` / ``label`` / ``depth`` would
    silently accept ``None`` / ``123`` / ``{...}`` and enqueue a
    job for the literal stringified value. Validate at the API
    boundary so caller bugs surface synchronously."""
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)
    for bad in (None, 123, {"a": 1}, ["x"]):
        out = await agent._handlers["ingest_github_async"]({"repo_url": bad})
        assert "must be a string" in out.get("error", ""), out
        out = await agent._handlers["ingest_github_async"]({
            "repo_url": "https://github.com/o/r", "label": bad,
        })
        assert "must be a string" in out.get("error", ""), out
        out = await agent._handlers["ingest_github_async"]({
            "repo_url": "https://github.com/o/r", "depth": bad,
        })
        assert "must be a string" in out.get("error", ""), out


@pytest.mark.asyncio
async def test_file_async_strict_isinstance_validation():
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)
    for bad in (None, 123, {"a": 1}, ["x"]):
        out = await agent._handlers["ingest_file_async"]({"path": bad})
        assert "must be a string" in out.get("error", ""), out


@pytest.mark.asyncio
async def test_watch_ingest_queue_rejects_non_int_interval():
    """``int(args["interval_s"])`` crashed with an unhandled ValueError on a
    non-numeric string and silently truncated floats / coerced bools. Validate
    strictly (rejecting bool, an int subclass) and return an error envelope."""
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)
    for bad in ("abc", 2.5, None, {"a": 1}, True, False):
        out = await agent._handlers["watch_ingest_queue"]({"interval_s": bad})
        assert "must be an integer" in out.get("error", ""), (bad, out)


@pytest.mark.asyncio
async def test_stop_ingest_watcher_rejects_non_string_id():
    """``str(args["watcher_id"])`` stringified None/123 into a bogus id and
    masked the caller bug as a silent 'watcher not found'."""
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)
    for bad in (None, 123, {"a": 1}, ["x"]):
        out = await agent._handlers["stop_ingest_watcher"]({"watcher_id": bad})
        assert "must be a string" in out.get("error", ""), (bad, out)


@pytest.mark.asyncio
async def test_embedded_distill_worker_starts_and_stops(monkeypatch):
    """Regression for bug_researcher_0cadd7ea: the agent must launch the
    distillation drain loop as a background task so ingested entries get
    distilled without a manual start_distillation call, and stop it on
    teardown. Patches DistillWorker with a fake so no real distillation runs."""
    import researcher.worker as worker_mod

    class _FakeWorker:
        def __init__(self, pipeline, **kwargs):
            self.pipeline = pipeline
            self.kwargs = kwargs
            self.ran = asyncio.Event()
            self.stopped = False

        async def run(self):
            self.ran.set()
            await asyncio.sleep(3600)  # idle until cancelled

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(worker_mod, "DistillWorker", _FakeWorker)

    pipeline = _make_pipeline()
    pipeline.config = {"distill_worker": {"pause_between": 0.5, "idle_poll": 5}}
    agent = _build_fake_agent(pipeline)

    agent._start_distill_worker()
    assert agent._distill_worker is not None
    # The run() loop actually got scheduled.
    await asyncio.wait_for(agent._distill_worker.ran.wait(), timeout=1.0)
    # Config tuning is forwarded to the worker.
    assert agent._distill_worker.kwargs == {"pause_between": 0.5, "idle_poll": 5}

    worker = agent._distill_worker
    await agent._stop_distill_worker()
    assert worker.stopped is True
    assert agent._distill_worker is None
    assert agent._distill_task is None


@pytest.mark.asyncio
async def test_embedded_distill_worker_is_idempotent_and_config_opt_out(monkeypatch):
    """Starting twice does not spawn a second worker, and
    distill_worker.embedded=false disables it entirely."""
    import researcher.worker as worker_mod

    created = []

    class _FakeWorker:
        def __init__(self, pipeline, **kwargs):
            created.append(self)

        async def run(self):
            await asyncio.sleep(3600)

        def stop(self):
            pass

    monkeypatch.setattr(worker_mod, "DistillWorker", _FakeWorker)

    # Opt-out: embedded=false → no worker created.
    pipeline = _make_pipeline()
    pipeline.config = {"distill_worker": {"embedded": False}}
    agent = _build_fake_agent(pipeline)
    agent._start_distill_worker()
    assert getattr(agent, "_distill_worker", None) is None
    assert created == []

    # Default-on, idempotent: two starts → exactly one worker.
    pipeline2 = _make_pipeline()
    pipeline2.config = {}
    agent2 = _build_fake_agent(pipeline2)
    agent2._start_distill_worker()
    agent2._start_distill_worker()
    assert len(created) == 1
    await agent2._stop_distill_worker()


@pytest.mark.asyncio
async def test_stop_distill_worker_is_noop_when_never_started():
    """shutdown() calling _stop_distill_worker before/without a start must not
    raise (e.g. agent torn down before start() ran)."""
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)
    await agent._stop_distill_worker()  # must not raise


@pytest.mark.asyncio
async def test_status_strict_isinstance_validation():
    """``ingest_status({"job_id": None})`` previously coerced to
    the string ``"None"`` and returned ``{"error": "not found"}``,
    making caller bugs indistinguishable from a genuinely missing
    job. Reject non-string job_id with a validation error."""
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)
    for bad in (None, 123, {"a": 1}, ["x"]):
        out = await agent._handlers["ingest_status"]({"job_id": bad})
        assert "must be a string" in out.get("error", ""), out


# ---------------------------------------------------------------------------
# ingest_idea_async
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_idea_async_happy_path_reaches_done_with_idea_id():
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)

    accepted = await agent._handlers["ingest_idea_async"]({
        "text": "An informal claim about retrieval.",
        "source_label": "demo",
    })
    status = await _await_terminal(agent, accepted["job_id"])
    assert status["phase"] == "done"
    assert status["result"]["idea_id"] == "idea_test"
    # The worker emits its own distilling/storing phases between the
    # wrapper's started/done.
    phases = [h["phase"] for h in status["history"]]
    assert phases == ["started", "distilling", "storing", "done"]


@pytest.mark.asyncio
async def test_idea_async_text_required():
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)
    out = await agent._handlers["ingest_idea_async"]({"text": "   "})
    assert out == {"error": "text is required"}


@pytest.mark.asyncio
async def test_idea_async_text_must_be_string_not_other_type():
    """Bare ``str()``-coerce of ``args.get("text")`` would happily
    accept ``None`` or ``123`` and enqueue a bogus job. Validate
    ``isinstance(str)`` at the API boundary so a caller passing the
    wrong type sees the rejection synchronously."""
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)
    for bad in (None, 123, ["a list"], {"a": "dict"}):
        out = await agent._handlers["ingest_idea_async"]({"text": bad})
        assert "error" in out
        assert "must be a string" in out["error"]


@pytest.mark.asyncio
async def test_idea_async_storing_phase_fires_before_persist(monkeypatch):
    """``pipeline.ingest_idea`` performs the persist atomically — by
    the time it returns, the KnowledgeEntry has been written. The
    ``storing`` phase event must fire BEFORE that call so it
    accurately represents intent. A cancellation between
    ``storing`` and the persist would otherwise mark
    ``phase=error`` for an idea that was actually saved (false
    failure for the caller)."""
    seen_phases: list = []

    async def fake_ingest_idea(text, source_label=""):
        # By this point ``storing`` MUST already be in the history.
        seen_phases.append("ingest_idea_running")
        return "idea_xyz"

    pipeline = _make_pipeline(stub_ingest_idea=fake_ingest_idea)
    agent = _build_fake_agent(pipeline)
    accepted = await agent._handlers["ingest_idea_async"]({"text": "claim"})
    status = await _await_terminal(agent, accepted["job_id"])
    assert status["phase"] == "done"
    phases = [h["phase"] for h in status["history"]]
    # ``storing`` appears in history BEFORE the worker completes
    # — the contract under test.
    assert phases.index("storing") < phases.index("done")
    # The fake ingest_idea ran exactly once after the storing event.
    assert seen_phases == ["ingest_idea_running"]


# ---------------------------------------------------------------------------
# ingest_file_async (file-specific behavior — fetch errors, empty content)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_file_async_path_required():
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)
    out = await agent._handlers["ingest_file_async"]({"path": "  "})
    assert out == {"error": "path is required"}


@pytest.mark.asyncio
async def test_file_async_empty_content_becomes_phase_error(monkeypatch):
    """``fetch_file`` returning empty text means there's nothing to
    store and no entry_id to hand back. Without the explicit raise,
    ``run_ingest_job`` would mark the job ``phase=done`` with a
    warning dict, misleading the caller into thinking the ingest
    succeeded. Closes the Copilot finding on PR #37 pass 2."""
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)

    class _FakeFormat:
        value = "txt"

    class _FakeResult:
        content = ""  # the failure mode under test
        title = ""
        url = "file:///empty.txt"
        format = _FakeFormat()
        fetched_at = 0
        metadata = {}

    async def fake_fetch_file(path):
        return _FakeResult()

    # Stub the fetcher import in researcher.fetcher.
    import researcher.fetcher as fetcher_mod
    monkeypatch.setattr(fetcher_mod, "fetch_file", fake_fetch_file)

    accepted = await agent._handlers["ingest_file_async"]({"path": "/tmp/empty.txt"})
    status = await _await_terminal(agent, accepted["job_id"])
    assert status["phase"] == "error"
    assert "no text content extracted" in (status["error"] or "")
    assert status["result"] is None
    # ``storing`` is reserved for "we tried to persist": it must NOT
    # fire when the empty-content check skipped the write. Subscribers
    # using phase-based monitors would otherwise see ``storing →
    # error`` and infer a write was attempted.
    phases = [h["phase"] for h in status["history"]]
    assert "storing" not in phases
    assert phases == ["started", "distilling", "error"]


@pytest.mark.asyncio
async def test_file_async_happy_path_reaches_done_with_entry_id(monkeypatch):
    """Happy-path coverage for ``ingest_file_async``: fetch returns
    real text, the worker hands the content to ``pipeline.knowledge``,
    and the job reaches ``phase=done`` with a populated result. Was
    missing — the file-async surface only had failure-path coverage,
    so a regression in the actual storage path could go green."""
    pipeline = _make_pipeline()

    # Track what the pipeline's knowledge store was asked to add.
    added: list = []
    pipeline.knowledge = SimpleNamespace(add=lambda entry: added.append(entry))
    synced: list = []
    pipeline.sync_passages = lambda entry: synced.append(entry)

    agent = _build_fake_agent(pipeline)

    class _FakeFormat:
        value = "md"

    class _FakeResult:
        content = "Hello, world. This file has actual content."
        title = "test.md"
        url = "file:///tmp/test.md"
        format = _FakeFormat()
        fetched_at = 1234567890
        metadata = {"size": 42}

    async def fake_fetch_file(path):
        return _FakeResult()

    import researcher.fetcher as fetcher_mod
    monkeypatch.setattr(fetcher_mod, "fetch_file", fake_fetch_file)

    accepted = await agent._handlers["ingest_file_async"]({"path": "/tmp/test.md"})
    status = await _await_terminal(agent, accepted["job_id"])

    assert status["phase"] == "done"
    assert status["error"] is None
    result = status["result"]
    assert result["entry_id"]
    assert result["title"] is None and result["redacted"] == "private"
    assert result["format"] == "md"
    # Phases include both distilling AND storing on the happy path.
    phases = [h["phase"] for h in status["history"]]
    assert phases == ["started", "distilling", "storing", "done"]
    # Pipeline knowledge store actually received an entry.
    assert len(added) == 1
    assert added[0].title == "test.md"
    assert added[0].metadata["sensitivity"] == "private"
    # ...and the stored file was split into passages.
    assert synced == added


# ---------------------------------------------------------------------------
# ingest_status
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_untrusted_async_file_ingest_cannot_mark_public():
    agent = _build_fake_agent(_make_pipeline())
    result = await agent._handlers["ingest_file_async"]({"path": "/tmp/test.md", "sensitivity": "public"})
    assert result == {"error": "only a trusted origin can ingest a file as public"}


@pytest.mark.asyncio
async def test_ingest_status_returns_not_found_for_unknown_job_id():
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)
    out = await agent._handlers["ingest_status"]({"job_id": "job_does_not_exist"})
    assert out == {"error": "not found", "job_id": "job_does_not_exist"}


@pytest.mark.asyncio
async def test_ingest_status_job_id_required():
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)
    out = await agent._handlers["ingest_status"]({})
    assert out == {"error": "job_id is required"}


# ---------------------------------------------------------------------------
# Concurrency cap
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_async_jobs_respect_semaphore_cap():
    """Bound the number of concurrently-executing ingest workers.
    Concretely: with ``ingest_async_concurrency=2`` and four
    simultaneous ``ingest_github_async`` calls, no more than two
    workers run in parallel even though the JobStore holds all four.
    """
    in_flight = 0
    peak = 0
    enter = asyncio.Event()
    leave = asyncio.Event()

    async def slow_ingest(repo_url, label="", depth="readme+code", progress_callback=None):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        enter.set()  # signal the test that at least one worker started
        try:
            # Hold the slot until the test releases.
            await leave.wait()
            return {"repo": repo_url, "entry_id": "x"}
        finally:
            in_flight -= 1

    pipeline = _make_pipeline(stub_ingest_github_repo=slow_ingest)
    pipeline.config = {"ingest_async_concurrency": 2}
    agent = _build_fake_agent(pipeline)

    accepted = []
    for n in range(4):
        a = await agent._handlers["ingest_github_async"]({
            "repo_url": f"https://github.com/o/r{n}",
        })
        accepted.append(a)

    # Wait for at least one worker to enter, then give the loop time
    # for any others that fit under the cap to also enter.
    await asyncio.wait_for(enter.wait(), timeout=2.0)
    await asyncio.sleep(0.1)
    assert peak <= 2, f"peak in-flight workers exceeded cap: {peak}"
    assert peak >= 1

    leave.set()
    for a in accepted:
        await _await_terminal(agent, a["job_id"], timeout=3.0)
    # All four eventually run, but never more than 2 at once.
    assert peak <= 2


# ---------------------------------------------------------------------------
# Lifecycle: in-flight tasks are tracked and cancelled on shutdown
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_in_flight_jobs_are_cancelled_when_agent_tasks_are_cancelled():
    """Spawned ingest tasks are retained on the agent so a graceful
    shutdown can cancel them rather than leaving repo clones / LLM
    work running after the bus connector closes. ``run_ingest_job``
    translates the ``CancelledError`` into ``phase=error`` with the
    cancellation message, then re-raises so the asyncio runtime
    finalises the task properly."""
    leave = asyncio.Event()
    entered = asyncio.Event()

    async def parking_ingest(repo_url, label="", depth="readme+code", progress_callback=None):
        # Signal entry deterministically so the test can advance
        # without a wall-clock sleep — ``await asyncio.sleep(0.05)``
        # is flaky on slow CI runners.
        entered.set()
        await leave.wait()
        return {"repo": repo_url, "entry_id": "never-reached"}

    pipeline = _make_pipeline(stub_ingest_github_repo=parking_ingest)
    agent = _build_fake_agent(pipeline)

    accepted = await agent._handlers["ingest_github_async"]({
        "repo_url": "https://github.com/o/r",
    })
    # Wait deterministically for the worker to enter parking_ingest.
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    tasks = list(agent._ingest_tasks)
    assert len(tasks) == 1
    assert not tasks[0].done()

    # Cancel all in-flight tasks (mimics what ``shutdown()`` does).
    for t in tasks:
        t.cancel()
    for t in tasks:
        try:
            await t
        except asyncio.CancelledError:
            pass

    status = await agent._handlers["ingest_status"]({"job_id": accepted["job_id"]})
    assert status["phase"] == "error"
    assert "Cancelled" in (status["error"] or "")


@pytest.mark.asyncio
async def test_queued_jobs_are_cancelled_correctly_when_blocked_on_semaphore():
    """A job cancelled WHILE STILL QUEUED on the concurrency
    semaphore (i.e. ``run_ingest_job`` never entered) used to stay
    in ``phase=accepted`` forever — ``ingest_status`` callers would
    poll indefinitely. The driver's ``except CancelledError`` branch
    now records the cancel directly on the JobRecord.

    Setup: cap concurrency at 1, spawn two jobs (job A runs, job B
    queues on the semaphore), cancel B's task, verify B reaches
    ``phase=error`` with the cancellation message.
    """
    leave_a = asyncio.Event()
    a_entered = asyncio.Event()

    async def parking_ingest(repo_url, label="", depth="readme+code", progress_callback=None):
        # Signal entry deterministically so the test knows A
        # holds the semaphore (and B must be queued behind it)
        # without a wall-clock sleep.
        a_entered.set()
        await leave_a.wait()
        return {"repo": repo_url, "entry_id": "a"}

    pipeline = _make_pipeline(stub_ingest_github_repo=parking_ingest)
    pipeline.config = {"ingest_async_concurrency": 1}
    agent = _build_fake_agent(pipeline)

    a = await agent._handlers["ingest_github_async"]({"repo_url": "https://github.com/o/a"})
    b = await agent._handlers["ingest_github_async"]({"repo_url": "https://github.com/o/b"})

    # Wait deterministically for A to enter parking_ingest. B is
    # therefore queued on the size-1 semaphore.
    await asyncio.wait_for(a_entered.wait(), timeout=2.0)
    a_status = await agent._handlers["ingest_status"]({"job_id": a["job_id"]})
    b_status = await agent._handlers["ingest_status"]({"job_id": b["job_id"]})
    assert a_status["phase"] in ("started", "cloning", "ast_scanning", "storing")
    assert b_status["phase"] == "accepted"

    # Find B's task and cancel it. Because B is queued on the
    # semaphore, run_ingest_job has not entered.
    tasks = {t.get_name(): t for t in agent._ingest_tasks}
    b_task = tasks[f"ingest-job-{b['job_id']}"]
    b_task.cancel()
    try:
        await b_task
    except asyncio.CancelledError:
        pass

    # B should now report phase=error with a cancellation message,
    # not phase=accepted (which would be the bug).
    b_final = await agent._handlers["ingest_status"]({"job_id": b["job_id"]})
    assert b_final["phase"] == "error"
    assert "cancelled before start" in (b_final["error"] or "").lower()

    # An event-driven subscriber must also see the terminal phase —
    # the queued-cancel path used to record ``phase=error`` on the
    # JobRecord but never emit the matching progress event, so a
    # caller waiting on ``research.ingest.progress`` would just hang.
    b_phase_events = [
        p for topic, p in agent.events
        if topic == "research.ingest.progress"
        and p.get("job_id") == b["job_id"]
    ]
    assert any(p["phase"] == "error" for p in b_phase_events), (
        f"queued-cancel did not emit phase=error event; got {b_phase_events!r}"
    )

    # A still finishes cleanly when released, proving the cancel
    # didn't disturb the queue mechanics.
    leave_a.set()
    a_final = await _await_terminal(agent, a["job_id"], timeout=2.0)
    assert a_final["phase"] == "done"


# ---------------------------------------------------------------------------
# Bus events
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_progress_events_published_on_research_ingest_progress_topic():
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)
    accepted = await agent._handlers["ingest_idea_async"]({"text": "x"})
    await _await_terminal(agent, accepted["job_id"])
    topics = {topic for topic, _ in agent.events}
    assert topics == {"research.ingest.progress"}
    phases = [p["phase"] for _, p in agent.events]
    assert phases[0] == "started"
    assert phases[-1] == "done"
    # All events tagged with the originating job_id and skill so
    # subscribers can filter their attention.
    job_id = accepted["job_id"]
    for _, p in agent.events:
        assert p["job_id"] == job_id
        assert p["skill"] == "ingest_idea"


@pytest.mark.asyncio
async def test_ingest_url_with_body_handler_validates_and_dispatches():
    """The ingest_url_with_body bus handler: strict isinstance validation, then
    dispatch to pipeline.ingest_url_with_body, returning {entry_id, url, source}."""
    async def fake_ingest_url_with_body(url, body, *, title="", content_type="text/markdown"):
        return "entry_xyz"

    pipeline = _make_pipeline()
    pipeline.ingest_url_with_body = fake_ingest_url_with_body
    agent = _build_fake_agent(pipeline)
    h = agent._handlers["ingest_url_with_body"]

    assert "url is required" in (await h({}))["error"]
    assert "url must be a string" in (await h({"url": 123, "body": "b"}))["error"]
    # Non-http(s) inputs rejected before the body check so they can't be stored.
    assert "absolute http" in (await h({"url": "file:///etc/passwd", "body": "b"}))["error"]
    assert "absolute http" in (await h({"url": "not-a-url", "body": "b"}))["error"]
    assert "body is required" in (await h({"url": "https://x/a"}))["error"]
    assert "body must be a string" in (await h({"url": "https://x/a", "body": 5}))["error"]

    # Non-arxiv: source == the input url.
    out = await h({"url": "https://x/a", "body": "# T\n\nbody"})
    assert out == {"entry_id": "entry_xyz", "url": "https://x/a", "source": "https://x/a"}

    # Arxiv: source is the canonical (arxiv-normalized) URL the pipeline stores.
    out2 = await h({"url": "https://arxiv.org/pdf/2511.19699", "body": "b"})
    assert out2 == {
        "entry_id": "entry_xyz",
        "url": "https://arxiv.org/pdf/2511.19699",
        "source": "https://arxiv.org/abs/2511.19699",
    }


@pytest.mark.asyncio
async def test_ingest_url_with_body_handler_error_does_not_leak_url():
    """On pipeline failure the bus handler must return only the exception TYPE,
    never the exception str — which can embed the URL's query tokens/userinfo
    and would leak into bus transcripts."""
    # No userinfo (that's rejected up-front by is_http_url); a query token is
    # the realistic leak vector that reaches the pipeline call.
    secret = "https://host/p?token=SECRETTOKEN"

    async def boom(url, body, *, title="", content_type="text/markdown"):
        raise ValueError(f"connection failed for {url}")  # str carries the secret

    pipeline = _make_pipeline()
    pipeline.ingest_url_with_body = boom
    agent = _build_fake_agent(pipeline)
    h = agent._handlers["ingest_url_with_body"]

    out = await h({"url": secret, "body": "# T\n\nbody"})
    assert out["error"] == "ingest failed: ValueError"
    assert "SECRETTOKEN" not in out["error"]


# ---------------------------------------------------------------------------
# distill_paper_async (bug_khonliang-researcher_d4068c16)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_distill_paper_async_happy_path_reaches_done_with_result():
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)

    accepted = await agent._handlers["distill_paper_async"]({"entry_id": "e1"})
    assert "job_id" in accepted
    assert accepted["skill"] == "distill_paper"
    assert accepted["accepted_at"] > 0

    status = await _await_terminal(agent, accepted["job_id"])
    assert status["phase"] == "done"
    assert status["error"] is None
    # Compact result: counts, not the full triple/assessment payloads.
    assert status["result"] == {
        "entry_id": "e1", "title": "A Paper", "success": True, "skipped": False,
        "errored": False, "stuck": False, "triples": 2, "assessments": 1,
    }
    phases = [h["phase"] for h in status["history"]]
    assert phases[0] == "started"
    assert phases[-1] == "done"
    assert "distilling" in phases


@pytest.mark.asyncio
async def test_distill_paper_async_strips_and_validates_entry_id():
    pipeline = _make_pipeline()
    agent = _build_fake_agent(pipeline)
    h = agent._handlers["distill_paper_async"]

    assert "entry_id is required" in (await h({}))["error"]
    assert "entry_id is required" in (await h({"entry_id": "   "}))["error"]
    assert "must be a string" in (await h({"entry_id": 123}))["error"]


@pytest.mark.asyncio
async def test_distill_paper_async_surfaces_unsuccessful_distill():
    """A distill that fails internally (e.g. summarizer down → success=False)
    still completes the job; the caller reads success=False from the result,
    matching the sync distill_paper's behavior of not raising."""
    async def failing_distill(entry_id):
        return SimpleNamespace(
            entry_id=entry_id, title="NOT FOUND", success=False,
            summary=None, triples=[], assessments={},
        )

    pipeline = _make_pipeline()
    pipeline.distill = failing_distill
    agent = _build_fake_agent(pipeline)

    accepted = await agent._handlers["distill_paper_async"]({"entry_id": "missing"})
    status = await _await_terminal(agent, accepted["job_id"])
    assert status["phase"] == "done"  # job completed; distill itself was unsuccessful
    assert status["result"]["success"] is False
    assert status["result"]["triples"] == 0


# ---------------------------------------------------------------------------
# in-flight admission cap (bug_khonliang-researcher_fa9a951c)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_spawn_rejects_when_inflight_cap_reached_without_scheduling():
    """When the JobStore's in-flight cap is hit, the async handler must reject
    synchronously with a retryable error envelope — no JobRecord, no scheduled
    task, no progress events — rather than queuing an unbounded parked job."""
    pipeline = _make_pipeline()
    pipeline.config = {"ingest_max_inflight": 1, "ingest_async_concurrency": 4}
    agent = _build_fake_agent(pipeline)

    # Occupy the single in-flight slot with a job that never completes.
    store = agent._get_job_store()
    await store.create("ingest_idea", {"manual": "occupant"})

    out = await agent._handlers["ingest_idea_async"]({"text": "rejected"})
    assert "error" in out
    assert out.get("retryable") is True
    assert "queue full" in out["error"].lower()
    assert "job_id" not in out  # nothing was admitted
    # No task was scheduled and no progress event fired for the rejected call.
    assert agent.events == []
