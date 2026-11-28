from pathlib import Path

import pytest
import yaml

from khonliang.client import OllamaClient
from khonliang_researcher import BaseResearchAgent
from researcher.pipeline import create_pipeline


def _write_config(tmp_path, config):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return str(path)


@pytest.mark.asyncio
async def test_assessor_and_relevance_defaults_match_example_and_sdk(tmp_path):
    config_path = _write_config(tmp_path, {})
    pipeline = create_pipeline(config_path)
    sdk = BaseResearchAgent(agent_id="test", bus_url="http://test", config_path=config_path)
    await sdk._setup()
    example = yaml.safe_load((Path(__file__).parents[1] / "config.example.yaml").read_text())

    assert pipeline.assessor.client.model == sdk.pool.get_client("assessor").model
    assert pipeline.assessor.client.model == example["models"]["assessor"]
    assert pipeline.relevance.threshold == example["relevance_threshold"]


def test_assessor_override(tmp_path):
    pipeline = create_pipeline(_write_config(tmp_path, {"models": {"assessor": "custom-assessor"}}))
    assert pipeline.assessor.client.model == "custom-assessor"


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [4_000, 20_000, 60_000])
@pytest.mark.parametrize("retry", [False, True])
async def test_all_paper_lengths_use_configured_summarizer(tmp_path, monkeypatch, length, retry):
    pipeline = create_pipeline(_write_config(tmp_path, {
        "models": {"summarizer": "custom-summary", "reviewer": "custom-escalation"},
    }))
    calls = []

    async def generate_json(self, *, prompt, constrained, model=None, **_):
        calls.append((model or self.model, constrained, prompt.split("\n\n", 1)[1]))
        return {} if retry and not constrained else {"abstract": "summary"}

    monkeypatch.setattr(OllamaClient, "generate_json", generate_json)
    text = "x" * length
    result = await pipeline.summarizer.handle(text)

    assert result == {"summary": {"abstract": "summary"}, "success": True, "model_used": "custom-summary"}
    expected = [("custom-summary", False, text[:12_000])]
    if retry:
        expected.append(("custom-summary", True, text[:12_000]))
    assert calls == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("reviewer", [None, "custom-escalation", "custom-summary"])
async def test_escalation_requires_distinct_configured_reviewer(tmp_path, monkeypatch, reviewer):
    models = {"summarizer": "custom-summary"}
    if reviewer:
        models["reviewer"] = reviewer
    pipeline = create_pipeline(_write_config(tmp_path, {"models": models}))
    calls = []

    async def generate_json(self, *, prompt, constrained, model=None, **_):
        actual = model or self.model
        calls.append((actual, constrained, len(prompt.split("\n\n", 1)[1])))
        if actual == "custom-summary":
            raise ValueError("Invalid summary JSON")
        return {"abstract": "escalated summary"}

    monkeypatch.setattr(OllamaClient, "generate_json", generate_json)
    result = await pipeline.summarizer.handle("x" * 60_000)

    expected = [("custom-summary", False, 12_000), ("custom-summary", True, 12_000)]
    if reviewer == "custom-escalation":
        expected.append(("custom-escalation", True, 16_000))
        assert result == {
            "summary": {"abstract": "escalated summary"},
            "success": True,
            "model_used": "custom-escalation",
        }
    else:
        assert result == {
            "summary": None,
            "success": False,
            "error": "Invalid summary JSON",
            "model_used": "custom-summary",
        }
    assert calls == expected
