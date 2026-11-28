"""Tests for repo-docs distillation primitives (fr_researcher_86a810a3)."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from khonliang_bus.store_client import StoreClient

from researcher.agent import _extend_with_native_handlers
from researcher.repo_docs import (
    MAX_CORPUS_CHARS,
    NORMATIVE_CLAIM_PROMPT_VERSION,
    cache_fingerprint,
    compute_corpus_hash,
    distill_repo_docs,
    extract_normative_claims,
    fingerprint_matches,
    normalize_corpus,
)


def test_normalize_corpus_sorted_by_path():
    out = normalize_corpus({"b.md": "B", "a.md": "A"})
    assert out.index("# a.md") < out.index("# b.md")


def test_normalize_corpus_normalizes_line_endings_and_trailing_whitespace():
    a = normalize_corpus({"x.md": "line1  \r\nline2\t \r\n"})
    b = normalize_corpus({"x.md": "line1\nline2\n"})
    assert a == b


def test_normalize_corpus_rejects_non_dict():
    with pytest.raises(TypeError):
        normalize_corpus("not a dict")  # type: ignore[arg-type]


def test_normalize_corpus_rejects_empty_dict():
    with pytest.raises(ValueError, match="content is required"):
        normalize_corpus({})


def test_normalize_corpus_rejects_non_string_body():
    with pytest.raises(TypeError, match="must be a string"):
        normalize_corpus({"x.md": 123})  # type: ignore[dict-item]


def test_compute_corpus_hash_is_stable_across_dict_order_and_line_endings():
    h1 = compute_corpus_hash({"a.md": "x\r\n", "b.md": "y  \n"})
    h2 = compute_corpus_hash({"b.md": "y\n", "a.md": "x\n"})
    assert h1 == h2


def test_compute_corpus_hash_differs_on_content_change():
    h1 = compute_corpus_hash({"a.md": "rule one"})
    h2 = compute_corpus_hash({"a.md": "rule two"})
    assert h1 != h2


def test_compute_corpus_hash_is_64_hex_chars():
    h = compute_corpus_hash({"a.md": "anything"})
    assert len(h) == 64
    assert all(c in "0123456789abcdef" for c in h)


def test_cache_fingerprint_round_trips():
    fp = cache_fingerprint(
        source_sha256="deadbeef", model="qwen2.5:7b", prompt_version="v1",
    )
    assert fingerprint_matches(fp, fp)
    # Missing key -> no match
    assert not fingerprint_matches({"source_sha256": "deadbeef"}, fp)
    # Different value -> no match
    assert not fingerprint_matches(
        {**fp, "model": "qwen2.5:32b"}, fp,
    )


def test_fingerprint_matches_rejects_non_dict_metadata():
    fp = cache_fingerprint(source_sha256="x", model="y", prompt_version="v1")
    assert not fingerprint_matches(None, fp)
    assert not fingerprint_matches("string", fp)


# ---------------------------------------------------------------------------
# extract_normative_claims (LLM transform with a mocked pool)
# ---------------------------------------------------------------------------


class _FakeClient:
    """Captures call args; returns a fixed digest."""

    def __init__(self, response: str = "- [source:README.md] never panic", model: str = "qwen2.5:7b"):
        self.response = response
        self.model = model
        self.last_kwargs: dict | None = None

    async def generate(self, **kwargs) -> str:
        self.last_kwargs = kwargs
        return self.response


class _FakePool:
    def __init__(self, client: _FakeClient):
        self.client = client
        self.last_role: str | None = None

    def get_client(self, role: str) -> _FakeClient:
        self.last_role = role
        return self.client


@pytest.mark.asyncio
async def test_extract_normative_claims_calls_summarizer_with_corpus():
    client = _FakeClient(response="- [source:README.md] always use Result types\n")
    pool = _FakePool(client)
    result = await extract_normative_claims(
        {"README.md": "All errors MUST be returned as Result.", "docs/intro.md": "Welcome!"},
        pool,
    )
    assert result["digest"] == "- [source:README.md] always use Result types"
    assert result["model"] == "qwen2.5:7b"
    assert result["prompt_version"] == NORMATIVE_CLAIM_PROMPT_VERSION
    assert pool.last_role == "summarizer"
    # Corpus must be present in the prompt, both paths included.
    prompt = client.last_kwargs["prompt"]
    assert "# README.md" in prompt
    assert "# docs/intro.md" in prompt
    assert client.last_kwargs["temperature"] == 0.0


@pytest.mark.asyncio
async def test_extract_normative_claims_respects_model_role_override():
    client = _FakeClient()
    pool = _FakePool(client)
    await extract_normative_claims(
        {"x.md": "Never block on I/O."},
        pool,
        model_role="reviewer",
    )
    assert pool.last_role == "reviewer"


@pytest.mark.asyncio
async def test_extract_normative_claims_rejects_oversized_corpus():
    big = "x" * (MAX_CORPUS_CHARS + 1)
    pool = _FakePool(_FakeClient())
    with pytest.raises(ValueError, match="exceeds max_corpus_chars"):
        await extract_normative_claims({"big.md": big}, pool)


# ---------------------------------------------------------------------------
# cache_artifact_id + distill_repo_docs end-to-end with a fake store
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("field", "value"), [
    ("source_sha256", "other-source"), ("model", "other-model"), ("prompt_version", "v2"),
])
def test_each_fingerprint_field_is_part_of_cache_key(field, value):
    fingerprint = cache_fingerprint(source_sha256="sha", model="qwen2.5:7b", prompt_version="v1")
    assert not fingerprint_matches({**fingerprint, field: value}, fingerprint)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["model", "content"])
async def test_distill_repo_docs_cache_misses_when_fingerprint_changes(change):
    store = AsyncMock(spec=StoreClient)
    pool = _FakePool(_FakeClient())
    content = {"a.md": "Original."}

    async def list_cache(*, metadata, **_kwargs):
        return {"artifacts": [{"id": "art_first"}] if metadata == first_metadata else []}

    store.artifact_list.return_value = {"artifacts": []}
    store.artifact_create.side_effect = [{"id": "art_first"}, {"id": "art_second"}]
    first = await distill_repo_docs(content=content, pool=pool, store_client=store)
    first_metadata = store.artifact_list.await_args.kwargs["metadata"]
    store.artifact_list.side_effect = list_cache
    if change == "model":
        pool.client = _FakeClient(model="qwen2.5:32b")
    else:
        content = {"a.md": "Changed."}
    second = await distill_repo_docs(content=content, pool=pool, store_client=store)
    assert not first["cache_hit"] and not second["cache_hit"]
    assert first["artifact_id"] == "art_first" and second["artifact_id"] == "art_second"
    store.artifact_get.assert_not_awaited()
    assert store.artifact_create.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["empty", "fingerprint-mismatch", "missing-text", "truncated"])
async def test_distill_repo_docs_verifies_cached_body(scenario):
    content = {"x.md": "rule"}
    pool = _FakePool(_FakeClient())
    metadata = cache_fingerprint(
        source_sha256=compute_corpus_hash(content), model=pool.client.model, prompt_version="v1",
    )
    body = "" if scenario == "empty" else "a complete digest"
    artifact = {
        "id": "art_existing", "kind": "researcher_distillation", "metadata": metadata,
        "size_bytes": len(body.encode()), "sha256": hashlib.sha256(body.encode()).hexdigest(),
    }
    page = {"artifact": artifact, "text": body, "truncated": False}
    if scenario == "fingerprint-mismatch":
        page["artifact"] = {**artifact, "metadata": {**metadata, "model": "other-model"}}
    elif scenario == "missing-text":
        del page["text"]
    elif scenario == "truncated":
        page.update(text=body[:3], truncated=True)
    empty_page = {"artifact": artifact, "text": "", "truncated": False}
    request = AsyncMock(side_effect=[{"artifacts": [artifact]}, page, empty_page])

    store = StoreClient(SimpleNamespace(request=request))
    result = await distill_repo_docs(content=content, pool=pool, store_client=store)
    if scenario == "empty":
        assert result["cache_hit"] is True and result["digest"] == ""
    else:
        assert "error" in result
        assert result["error_code"] == "unavailable"
    assert pool.client.last_kwargs is None
    operations = ["artifact_list", "artifact_get"]
    if scenario == "truncated":
        operations.append("artifact_get")
    assert [call.kwargs["operation"] for call in request.await_args_list] == operations
    assert request.await_args_list[1].kwargs["args"] == {
        "id": "art_existing", "offset": 0, "max_chars": 20_000,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("replies", "error"), [
    ([{"result": []}], "artifact_list: malformed Store result"),
    ([{"artifacts": []}, {"result": []}], "artifact_create: malformed Store result"),
    ([{"artifacts": []}, {"result": {"sha256": "digest", "size_bytes": 4}}], "artifact_create: incomplete Store result"),
])
async def test_distill_repo_docs_refuses_unconfirmed_cache_results(replies, error):
    request = AsyncMock(side_effect=replies)
    store = StoreClient(SimpleNamespace(request=request))
    result = await distill_repo_docs(
        content={"x.md": "rule"}, pool=_FakePool(_FakeClient()), store_client=store,
    )
    assert result == {"error": error, "error_code": "unavailable"}
    assert request.await_count == len(replies)


@pytest.mark.asyncio
async def test_distill_repo_docs_rejects_unsupported_prompt_version():
    pool = _FakePool(_FakeClient())
    store = AsyncMock(spec=StoreClient)
    result = await distill_repo_docs(
        content={"x.md": "rule"}, pool=pool, store_client=store, prompt_version="v2-does-not-exist",
    )
    assert "unsupported prompt_version" in result["error"]
    assert pool.last_role is None
    assert not store.mock_calls


@pytest.fixture
def repo_docs_handler():
    request = AsyncMock(side_effect=[
        {"result": {"artifacts": []}},
        {"result": {"id": "art_store_issued", "sha256": "digest", "size_bytes": 4}},
    ])
    agent = SimpleNamespace(
        agent_id="researcher-test", request=request, _handlers={}, register_skills=lambda: [],
    )
    pipeline = SimpleNamespace(pool=_FakePool(_FakeClient(response="rule")), paper_documents=SimpleNamespace())
    _extend_with_native_handlers(agent, pipeline)
    return agent._handlers["distill_repo_docs"], request


@pytest.mark.asyncio
async def test_registered_distill_repo_docs_publishes_fingerprint_and_provenance(repo_docs_handler):
    handler, request = repo_docs_handler
    content = {"a.md": "Always do X."}
    out = await handler({"content": content, "repo_name": "alpha"})
    assert out["artifact_id"] == "art_store_issued"
    assert out["cache_hit"] is False and out["repo_name"] == "alpha"
    lookup, create = (call.kwargs for call in request.await_args_list)
    assert lookup["agent_id"] == create["agent_id"] == "store-primary"
    assert lookup["operation"] == "artifact_list"
    assert create["operation"] == "artifact_create"
    fingerprint = {
        "source_sha256": compute_corpus_hash(content),
        "model": "qwen2.5:7b",
        "prompt_version": NORMATIVE_CLAIM_PROMPT_VERSION,
    }
    assert lookup["args"]["metadata"] == fingerprint
    assert create["args"]["metadata"] == {**fingerprint, "repo_name": "alpha", "file_count": 1}
    assert create["args"]["producer"] == "researcher-test"
    assert create["args"]["kind"] == "researcher_distillation"
    assert "id" not in create["args"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("args", "error"), [
    ({"content": "not a dict"}, "object mapping"),
    ({"content": {}}, "required"),
    ({}, "object mapping"),
    ({"content": {"a.md": 42}}, "must be a string"),
])
async def test_distill_repo_docs_handler_validates_args(repo_docs_handler, args, error):
    handler, request = repo_docs_handler
    assert error in (await handler(args))["error"]
    request.assert_not_awaited()
