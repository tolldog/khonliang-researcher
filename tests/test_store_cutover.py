"""Tests for the opt-in artifact backend (requires the typed Store client)."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

store_client = pytest.importorskip("khonliang_bus.store_client")
from khonliang_bus.store_client import StoreCapacity, StoreClient, StoreNotFound, StoreUnavailable

from researcher.agent import _extend_with_native_handlers, ingest_from_artifact, stage_payload
from researcher.repo_docs import (
    cache_artifact_id,
    cache_fingerprint,
    compute_corpus_hash,
    distill_repo_docs,
    fingerprint_matches,
)
from test_repo_docs import _FakeClient, _FakePool
from test_store_integration import _MockAgent, _MockPipeline


def _store_window(artifact_id: str, body: str, text: str, *, truncated: bool) -> dict:
    data = body.encode("utf-8")
    return {
        "artifact": {
            "id": artifact_id, "producer": "legacy-producer",
            "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        },
        "text": text, "truncated": truncated,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", [None, "bus", "store"])
async def test_artifact_backend_config_routes_registered_stage_skill(backend, monkeypatch):
    fake = AsyncMock(spec=StoreClient)
    fake.artifact_create.return_value = {"id": "art_store_issued"}
    monkeypatch.setattr(store_client, "StoreClient", lambda _: fake)
    request = AsyncMock(return_value={"result": {"id": "art_legacy"}})
    agent = SimpleNamespace(
        agent_id="researcher-test", _handlers={}, register_skills=lambda: [], request=request,
    )
    config = {"artifacts": {"backend": backend}} if backend else {}
    _extend_with_native_handlers(agent, SimpleNamespace(config=config))
    out = await agent._handlers["stage_payload"]({"content": "payload"})
    if backend == "store":
        assert out == {"artifact_id": "art_store_issued"}
        fake.artifact_create.assert_awaited_once_with(
            kind="staged_payload", title="payload", content="payload",
            content_type="text/plain", producer="researcher-test", metadata={"source": {}},
        )
        request.assert_not_awaited()
    else:
        assert out == {"artifact_id": "art_legacy"}
        assert request.await_args.kwargs["agent_type"] == "store"
        fake.artifact_create.assert_not_awaited()


@pytest.mark.asyncio
async def test_stage_store_capacity_error_surfaces_without_fallback():
    fake = AsyncMock(spec=StoreClient)
    fake.artifact_create.side_effect = StoreCapacity("quota exhausted")
    agent = _MockAgent()
    out = await stage_payload(agent, {"content": "payload"}, store_client=fake)
    assert out == {"error": "quota exhausted", "error_code": "capacity"}
    assert not agent.calls


@pytest.mark.asyncio
async def test_ingest_store_pages_and_verifies_full_unicode_body_under_hold():
    first, second = "é🦉" * 10_000, "\nlast page"
    artifact_id = "art_imported"
    fake = AsyncMock(spec=StoreClient)
    fake.artifact_get.side_effect = [
        _store_window(artifact_id, first + second, first, truncated=True),
        _store_window(artifact_id, first + second, second, truncated=False),
    ]
    pipeline = _MockPipeline()
    agent = _MockAgent()
    out = await ingest_from_artifact(agent, pipeline, {"artifact_id": artifact_id}, store_client=fake)
    assert out["idea_id"] == "idea_test"
    assert out["artifact_id"] == artifact_id
    assert pipeline.calls == [(first + second, "legacy-producer")]
    assert [call[0] for call in fake.mock_calls] == [
        "artifact_hold", "artifact_get", "artifact_get", "artifact_release",
    ]
    assert [call.kwargs["offset"] for call in fake.artifact_get.await_args_list] == [0, len(first)]
    holder = fake.artifact_hold.await_args.kwargs["holder"]
    assert holder.startswith("researcher-test:ingest-")
    fake.artifact_release.assert_awaited_once_with(artifact_id, holder=holder)
    assert not agent.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_text,truncated", [("same-size?", False), ("", True), ("original", True)])
async def test_ingest_store_refuses_unverified_body_and_releases_hold(bad_text, truncated):
    fake = AsyncMock(spec=StoreClient)
    fake.artifact_get.return_value = _store_window(
        "art_old", "original", bad_text, truncated=truncated,
    )
    pipeline = _MockPipeline()
    out = await ingest_from_artifact(
        _MockAgent(), pipeline, {"artifact_id": "art_old"}, store_client=fake,
    )
    assert out["error_code"] == "unavailable"
    assert not pipeline.calls
    fake.artifact_release.assert_awaited_once()


@pytest.mark.asyncio
async def test_ingest_store_not_found_on_hold_does_not_read_or_publish():
    fake = AsyncMock(spec=StoreClient)
    fake.artifact_hold.side_effect = StoreNotFound("expired artifact")
    pipeline = _MockPipeline()
    out = await ingest_from_artifact(
        _MockAgent(), pipeline, {"artifact_id": "art_old"}, store_client=fake,
    )
    assert out == {"error": "expired artifact", "error_code": "not_found"}
    assert not pipeline.calls
    fake.artifact_get.assert_not_awaited()
    fake.artifact_release.assert_not_awaited()


@pytest.mark.asyncio
async def test_ingest_store_release_failure_reports_already_persisted_idea():
    fake = AsyncMock(spec=StoreClient)
    fake.artifact_get.return_value = _store_window(
        "art_old", "payload", "payload", truncated=False,
    )
    fake.artifact_release.side_effect = StoreUnavailable("no release confirmation")
    out = await ingest_from_artifact(
        _MockAgent(), _MockPipeline(), {"artifact_id": "art_old"}, store_client=fake,
    )
    assert out["idea_id"] == "idea_test"
    assert out["error_code"] == "unavailable"
    assert out["error"] == "no release confirmation"


@pytest.mark.asyncio
async def test_repo_docs_store_metadata_mapping_reuses_import_and_rotates_id_after_eviction():
    content = {"a.md": "rule"}
    producer = "researcher-test"
    digest = "Remember the rule."
    pool = _FakePool(_FakeClient(response=digest))
    fingerprint = cache_fingerprint(
        source_sha256=compute_corpus_hash(content), model=pool.client.model,
        prompt_version="v1",
    )
    imported_id = cache_artifact_id(fingerprint["source_sha256"], pool.client.model, "v1")
    artifact = {
        "id": imported_id, "kind": "researcher_distillation", "producer": producer,
        "metadata": fingerprint, "size_bytes": len(digest.encode("utf-8")),
        "sha256": hashlib.sha256(digest.encode("utf-8")).hexdigest(),
    }
    store = AsyncMock(spec=StoreClient)
    store.artifact_list.return_value = {"artifacts": [artifact]}
    store.artifact_get.return_value = {"artifact": artifact, "text": digest, "truncated": False}

    async def distill(repo_name):
        return await distill_repo_docs(
            content=content, pool=pool, store_client=store, producer=producer, repo_name=repo_name,
        )

    hit = await distill("current caller")
    assert hit["artifact_id"] == imported_id and hit["cache_hit"] is True
    assert hit["digest"] == digest and hit["repo_name"] == "current caller"
    assert pool.client.last_kwargs is None
    store.artifact_list.assert_awaited_once_with(
        kind="researcher_distillation", producer=producer, metadata=fingerprint, limit=1,
    )
    store.artifact_create.assert_not_awaited()

    store.artifact_list.return_value = {"artifacts": []}
    store.artifact_create.return_value = {"id": "art_first_store"}
    first = await distill("current caller")
    first_args = store.artifact_create.await_args.kwargs
    assert first["artifact_id"] == "art_first_store" and first["cache_hit"] is False
    assert "id" not in first_args
    assert fingerprint_matches(first_args["metadata"], fingerprint)
    assert first_args["idempotency_key"].startswith("repodocs:")

    artifact = {**artifact, "id": first["artifact_id"], "metadata": first_args["metadata"]}
    store.artifact_list.return_value = {"artifacts": [artifact]}
    store.artifact_get.return_value = {"artifact": artifact, "text": digest, "truncated": False}
    again = await distill("different caller")
    assert again["artifact_id"] == first["artifact_id"] and again["cache_hit"] is True

    # Eviction removes the live metadata row but Store may still retain the
    # old replay key. The same fingerprint must use a new attempt key.
    store.artifact_list.return_value = {"artifacts": []}
    store.artifact_create.return_value = {"id": "art_second_store"}
    second = await distill("current caller")
    assert second["artifact_id"] == "art_second_store" and second["cache_hit"] is False
    key = store.artifact_create.await_args.kwargs["idempotency_key"]
    assert key.rsplit(":", 1)[0] == first_args["idempotency_key"].rsplit(":", 1)[0]
    assert key != first_args["idempotency_key"]
    store.artifact_hold.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation,error",
    [
        ("artifact_list", StoreUnavailable("Store offline")),
        ("artifact_get", StoreNotFound("artifact evicted during read")),
        ("artifact_create", StoreCapacity("quota exhausted")),
    ],
)
async def test_repo_docs_store_errors_are_not_masked_as_misses(operation, error):
    store = AsyncMock(spec=StoreClient)
    store.artifact_list.return_value = {
        "artifacts": [{"id": "art_existing"}] if operation == "artifact_get" else [],
    }
    getattr(store, operation).side_effect = error
    pool = _FakePool(_FakeClient(response="- claim"))
    out = await distill_repo_docs(content={"a.md": "rule"}, pool=pool, store_client=store)
    assert out == {"error": str(error), "error_code": error.code}
    if operation != "artifact_create":
        assert pool.client.last_kwargs is None
        store.artifact_create.assert_not_awaited()
