import json
from contextlib import asynccontextmanager

import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestServer
from khonliang.knowledge.store import EntryStatus, KnowledgeEntry, Tier

from researcher.pipeline import create_pipeline, load_config
from researcher.server import create_research_server


def _write_config(tmp_path, config):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path)


@asynccontextmanager
async def _running_pipeline(
    tmp_path, models=None, missing_models=(), prose_unless_json=False, unavailable=False
):
    calls = []

    async def generate(request):
        body = await request.json()
        calls.append((request.headers["X-Khonliang-Role"], body))
        if body["model"] in missing_models:
            return web.json_response({"error": "model not found"}, status=404)
        if unavailable:
            return web.json_response({"error": "overloaded"}, status=503)
        if prose_unless_json and body.get("format") != "json":
            return web.json_response({"response": "### Summary\n\nA markdown answer."})
        return web.json_response({"response": json.dumps({"title": "Test paper"})})

    app = web.Application()
    app.router.add_post("/api/generate", generate)
    async with TestServer(app) as dispatcher:
        config = {"ollama_url": str(dispatcher.make_url("/"))}
        if models is not None:
            config["models"] = models
        pipeline = create_pipeline(_write_config(tmp_path, config))
        try:
            yield pipeline, calls
        finally:
            await pipeline.pool.close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("length,model,input_chars", [
    (8_000, "qwen2.5:7b", 8_000),
    (8_001, "qwen2.5:7b", 8_001),
    (50_000, "qwen2.5:7b", 12_000),
    (50_001, "qwen2.5:32b", 16_000),
])
async def test_default_tier_boundaries(tmp_path, length, model, input_chars):
    async with _running_pipeline(tmp_path) as (pipeline, calls):
        result = await pipeline.summarizer.handle("x" * length)
    assert result["success"]
    [(role, body)] = calls
    assert role == "summarizer"
    assert body["model"] == model
    assert body["prompt"].endswith("\n\n" + "x" * input_chars)
    assert "format" not in body


@pytest.mark.asyncio
async def test_default_fallback(tmp_path):
    async with _running_pipeline(tmp_path, missing_models=("qwen2.5:7b",)) as (pipeline, calls):
        result = await pipeline.summarizer.handle("x" * 20_000)
    assert result["success"]
    assert [(role, body["model"], body.get("format")) for role, body in calls] == [
        ("summarizer", "qwen2.5:7b", None),
        ("summarizer", "qwen2.5:32b", "json"),
    ]
    assert calls[-1][1]["prompt"].endswith("\n\n" + "x" * 16_000)


@pytest.mark.asyncio
async def test_configured_tiers_and_fallback_are_sent_under_summarizer_role(tmp_path):
    models = {
        "summarizer": "different-pool-default",
        "summarizer_tiers": [
            {"max_chars": 10, "model": "small-model", "max_input_chars": 6},
            {"max_chars": None, "model": "large-model", "max_input_chars": 8},
        ],
        "summarizer_fallback_model": "retry-model",
    }
    async with _running_pipeline(tmp_path, models, ("large-model",)) as (pipeline, calls):
        small = await pipeline.summarizer.handle("x" * 10)
        large = await pipeline.summarizer.handle("x" * 11)
    assert small["success"] and large["success"]
    assert [
        (role, body["model"], body["prompt"].rsplit("\n\n", 1)[-1], body.get("format"))
        for role, body in calls
    ] == [
        ("summarizer", "small-model", "x" * 6, None),
        ("summarizer", "large-model", "x" * 8, None),
        ("summarizer", "retry-model", "x" * 11, "json"),
    ]


@pytest.mark.asyncio
async def test_distill_tool_reports_missing_model_and_status(tmp_path):
    async with _running_pipeline(tmp_path, missing_models=("qwen2.5:32b",)) as (pipeline, calls):
        pipeline.knowledge.add(KnowledgeEntry(
            id="p1", tier=Tier.IMPORTED, title="Test paper", content="x" * 50_001,
            scope="research", tags=["paper"], status=EntryStatus.INGESTED,
        ))
        server = create_research_server(pipeline)
        response = await server.call_tool("distill_paper", {"entry_id": "p1"})
    assert "Distillation failed for p1" in response[-1]["result"]
    assert "Summarizer model 'qwen2.5:32b' not found (HTTP 404)" in response[-1]["result"]
    assert pipeline.knowledge.get("p1").status == EntryStatus.FAILED
    # The selected model already matches the default fallback; do not try it again.
    assert [body["model"] for _, body in calls] == ["qwen2.5:32b"]


@pytest.mark.asyncio
async def test_prose_answer_retries_same_model_in_json_mode(tmp_path):
    """The large tier and the default fallback are the same model; a
    prose (non-JSON) first answer must still get one JSON-mode retry."""
    async with _running_pipeline(tmp_path, prose_unless_json=True) as (pipeline, calls):
        result = await pipeline.summarizer.handle("x" * 50_001)
    assert result["success"]
    assert [(body["model"], body.get("format")) for _, body in calls] == [
        ("qwen2.5:32b", None),
        ("qwen2.5:32b", "json"),
    ]


@pytest.mark.asyncio
async def test_unavailable_same_model_is_not_retried(tmp_path):
    """Large tier == fallback: an unavailable engine must not get a second
    full 32b attempt (it only doubles the time the distill lock is held)."""
    async with _running_pipeline(tmp_path, unavailable=True) as (pipeline, calls):
        result = await pipeline.summarizer.handle("x" * 50_001)
    assert not result["success"]
    # The client's own transport retries may repeat the first request; the
    # role-level JSON-mode retry must not happen.
    assert calls
    assert {(body["model"], body.get("format")) for _, body in calls} == {("qwen2.5:32b", None)}


def test_empty_models_key_loads_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("ollama_url: http://localhost:11434\nmodels:\n")
    assert load_config(str(path))["models"] == {}


_UNBOUNDED = {"max_chars": None, "model": "large-model", "max_input_chars": 16_000}


@pytest.mark.parametrize("models,match", [
    ({"summarizer_fallback_model": " "}, r"summarizer_fallback_model.*non-empty"),
    ({"summarizer_tiers": []}, r"summarizer_tiers.*non-empty list"),
    ({"summarizer_tiers": [{**_UNBOUNDED, "max_chars": 30}]}, r"max_chars.*unbounded"),
    ({"summarizer_tiers": [_UNBOUNDED, _UNBOUNDED]}, r"max_chars.*positive integer"),
    ({"summarizer_tiers": [
        {**_UNBOUNDED, "max_chars": 30}, {**_UNBOUNDED, "max_chars": 29}, _UNBOUNDED,
    ]}, r"max_chars.*strictly ascending"),
    ({"summarizer_tiers": [{**_UNBOUNDED, "model": " "}]}, r"\.model.*non-empty"),
    ({"summarizer_tiers": [{**_UNBOUNDED, "max_input_chars": 0}]}, r"max_input_chars.*positive integer"),
])
def test_invalid_model_config_rejected_at_load(tmp_path, models, match):
    with pytest.raises(ValueError, match=match):
        load_config(_write_config(tmp_path, {"models": models}))
