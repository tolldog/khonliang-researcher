"""Staged payload validation, provenance and ingest result contracts."""

from __future__ import annotations

import hashlib
from unittest.mock import AsyncMock

import pytest
from khonliang_bus.store_client import StoreClient

from researcher.agent import ingest_from_artifact, stage_payload


class _MockAgent:
    agent_id = "researcher-test"

    def __init__(self):
        self.request = AsyncMock()


class _MockPipeline:
    """Stub pipeline whose ``ingest_idea`` returns a canned id.

    Records the ``(text, source_label)`` it was called with so
    tests can assert the right bytes were threaded through.
    """

    def __init__(self, idea_id: str = "idea_test", *, raise_runtime: str | None = None) -> None:
        self.idea_id = idea_id
        self.raise_runtime = raise_runtime
        self.calls: list[tuple[str, str]] = []

    async def ingest_idea(self, text: str, source_label: str) -> str:
        self.calls.append((text, source_label))
        if self.raise_runtime is not None:
            raise RuntimeError(self.raise_runtime)
        return self.idea_id


@pytest.fixture
def store():
    client = AsyncMock(spec=StoreClient)
    client.artifact_create.return_value = {"id": "art_store_issued"}
    return client


@pytest.mark.asyncio
async def test_stage_payload_preserves_provenance(store):
    out = await stage_payload(
        _MockAgent(),
        {
            "content": "hello world",
            "kind_hint": " github-url ",
            "source": {"url": "http://example.com", "fetcher": "test"},
        },
        store_client=store,
    )
    assert out == {"artifact_id": "art_store_issued"}
    store.artifact_create.assert_awaited_once_with(
        kind="staged_payload",
        title="hello world",
        content="hello world",
        content_type="text/plain",
        producer="researcher-test",
        metadata={
            "source": {"url": "http://example.com", "fetcher": "test"},
            "kind_hint": "github-url",
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("content", "title", "content_type", "expected_title", "expected_type"), [
    ("x" * 200 + "\nsecond line", "", "", "x" * 79 + "…", "text/plain"),
    ("\n\n# Real Title\n\nbody text", "", "  text/markdown  ", "# Real Title", "text/markdown"),
    ("anything", "  My Important Doc  ", "   ", "My Important Doc", "text/plain"),
])
async def test_stage_payload_normalizes_title_and_content_type(
    store, content, title, content_type, expected_title, expected_type,
):
    await stage_payload(
        _MockAgent(), {"content": content, "title": title, "content_type": content_type},
        store_client=store,
    )
    assert store.artifact_create.await_args.kwargs["title"] == expected_title
    assert store.artifact_create.await_args.kwargs["content_type"] == expected_type


@pytest.mark.asyncio
@pytest.mark.parametrize(("args", "error"), [
    ({}, "content is required"),
    ({"content": ""}, "content is required"),
    ({"content": "\n\n   \t  \n"}, "content is required"),
    ({"content": 42}, "content must be a string"),
    ({"content": "x", "kind_hint": 42}, "kind_hint must be a string"),
    ({"content": "x", "title": ["a", "b"]}, "title must be a string"),
    ({"content": "x", "content_type": {"mime": "text/plain"}}, "content_type must be a string"),
    ({"content": "x", "source": []}, "source must be an object"),
])
async def test_invalid_stage_args_do_not_reach_store(store, args, error):
    assert await stage_payload(_MockAgent(), args, store_client=store) == {"error": error}
    store.artifact_create.assert_not_awaited()


@pytest.mark.asyncio
async def test_stage_payload_requires_confirmed_id():
    agent = _MockAgent()
    agent.request.return_value = {"result": {"sha256": "digest", "size_bytes": 1}}
    assert await stage_payload(agent, {"content": "x"}, store_client=StoreClient(agent)) == {
        "error": "artifact_create: incomplete Store result", "error_code": "unavailable",
    }


def _view(content):
    data = content.encode("utf-8")
    return {
        "artifact": {
            "id": "art_x", "producer": "fetcher-a",
            "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data),
        },
        "text": content, "truncated": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("override", "source_label"), [("", "fetcher-a"), (" override ", "override")])
async def test_ingest_from_artifact_preserves_lineage_and_hints(store, override, source_label):
    store.artifact_get.return_value = _view("raw payload bytes")
    pipeline = _MockPipeline(idea_id="idea_42")
    hints = {"force_type": "github-url"}
    out = await ingest_from_artifact(
        _MockAgent(), pipeline, {"artifact_id": "art_x", "hints": hints, "source_label": override},
        store_client=store,
    )
    assert out == {
        "idea_id": "idea_42", "artifact_id": "art_x", "source_label": source_label, "hints": hints,
    }
    assert pipeline.calls == [("raw payload bytes", source_label)]
    store.artifact_get.assert_awaited_once_with("art_x", offset=0, max_chars=20_000)


@pytest.mark.asyncio
@pytest.mark.parametrize(("args", "error"), [
    ({}, "artifact_id is required"),
    ({"artifact_id": 12345}, "artifact_id must be a string"),
    ({"artifact_id": "art_x", "source_label": {"name": "x"}}, "source_label must be a string"),
    ({"artifact_id": "art_x", "hints": "not-a-dict"}, "hints must be an object"),
])
async def test_invalid_ingest_args_do_not_reach_store(store, args, error):
    pipeline = _MockPipeline()
    assert await ingest_from_artifact(_MockAgent(), pipeline, args, store_client=store) == {
        "error": error,
    }
    store.artifact_hold.assert_not_awaited()
    assert not pipeline.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("body", ["", "   \n\n\t  \n   "])
async def test_ingest_from_artifact_handles_empty_content(store, body):
    store.artifact_get.return_value = _view(body)
    pipeline = _MockPipeline()
    assert await ingest_from_artifact(
        _MockAgent(), pipeline, {"artifact_id": "art_x"}, store_client=store,
    ) == {"error": "store returned empty content"}
    assert not pipeline.calls
    store.artifact_release.assert_awaited_once()


@pytest.mark.asyncio
async def test_ingest_from_artifact_surfaces_pipeline_failure(store):
    store.artifact_get.return_value = _view("ok content")
    pipeline = _MockPipeline(raise_runtime="LLM down")
    assert await ingest_from_artifact(
        _MockAgent(), pipeline, {"artifact_id": "art_x"}, store_client=store,
    ) == {"error": "ingest failed: LLM down"}
    store.artifact_release.assert_awaited_once()
