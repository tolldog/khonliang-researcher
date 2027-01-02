"""Agent-level tests for the catalog_* bus handlers (fr_researcher_bbe95f12).

Mirrors the fake-agent harness in test_agent_ingest_async.py: wires
``_extend_with_native_handlers`` against a stub pipeline and drives the
registered ``_handlers`` dict directly, without a real BaseAgent/bus.
"""

from __future__ import annotations

from contextlib import nullcontext
from types import MethodType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from khonliang_bus.context import _request_scope

# khonliang-librarian-lib is an optional `[catalog]` extra (pyproject.toml),
# not a hard dependency. Several tests here build a REAL SelfCatalog via
# build_self_catalog() and upsert real IndexRecords into it, so this whole
# file needs the extra installed — skip cleanly rather than failing a
# default `pip install -e .` (no `.[catalog]`) environment, which is
# exactly the environment this feature is supposed to tolerate gracefully.
pytest.importorskip("librarian_lib")

from researcher.self_catalog import build_self_catalog


def _build_fake_agent(pipeline_stub: Any, *, request=None) -> Any:
    from researcher.agent import _extend_with_native_handlers

    agent = SimpleNamespace(
        agent_id="test-researcher",
        agent_type="researcher",
        version="0.0.0-test",
        bus_url="http://test",
        config_path="/tmp/test.yaml",
        _handlers={},
        register_skills=lambda: [],
        register_collaborations=lambda: [],
    )
    if request is not None:
        agent.request = request
    _extend_with_native_handlers(agent, pipeline_stub)
    return agent


def _pipeline_without_catalog() -> Any:
    return SimpleNamespace(config={})


def _pipeline_with_catalog(tmp_path) -> Any:
    catalog = build_self_catalog({"db_path": str(tmp_path / "researcher.db")})
    return SimpleNamespace(config={}, catalog=catalog), catalog


@pytest.mark.asyncio
async def test_catalog_query_disabled_when_no_catalog():
    agent = _build_fake_agent(_pipeline_without_catalog())
    handler = agent._handlers["catalog_query"]
    result = await handler({"project": "khonliang"})
    assert "error" in result


@pytest.mark.asyncio
async def test_catalog_query_requires_project():
    agent = _build_fake_agent(_pipeline_without_catalog())
    handler = agent._handlers["catalog_query"]
    result = await handler({})
    assert "error" in result


@pytest.mark.asyncio
async def test_catalog_query_returns_upserted_records(tmp_path):
    pipeline, catalog = _pipeline_with_catalog(tmp_path)
    agent = _build_fake_agent(pipeline)

    from librarian_lib import IndexRecord

    catalog.upsert(
        IndexRecord(
            project="khonliang",
            source="researcher-primary",
            record_id="p1",
            schema_version=1,
            kind="paper",
            text="Title\n\nAbstract",
            facets={"sensitivity": "public"},
        )
    )

    handler = agent._handlers["catalog_query"]
    result = await handler({"project": "khonliang"})
    assert result["count"] == 1
    assert result["rows"][0]["record_id"] == "p1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("Consensus voting for multi-agent systems", "CONSENSUS"),
        ("Schünemann lived on this Straße", "Schunemann STRASSE"),
        ("Schünemann lived on this Straße", "Sch_ne% STRASSE"),
    ],
)
async def test_catalog_search_text_fallback(tmp_path, text, query):
    pipeline, catalog = _pipeline_with_catalog(tmp_path)
    agent = _build_fake_agent(pipeline)

    from librarian_lib import IndexRecord

    catalog.upsert(
        IndexRecord(
            project="khonliang",
            source="researcher-primary",
            record_id="p1",
            schema_version=1,
            kind="paper",
            text=text,
            facets={"sensitivity": "public"},
        )
    )

    handler = agent._handlers["catalog_search"]
    with _request_scope({"origin": "mcp", "trace_id": "trace"}, from_websocket=True):
        result = await handler({"project": "khonliang", "query_text": query})
    assert result["mode"] == "text_fallback"
    assert [row["text"] for row in result["rows"]] == [text]


@pytest.mark.asyncio
async def test_public_catalog_hits_are_not_lost_after_private_pages(tmp_path):
    from librarian_lib import IndexRecord

    pipeline, catalog = _pipeline_with_catalog(tmp_path)
    catalog.upsert(IndexRecord(project="archive", source="researcher-primary", record_id="old-public",
                               schema_version=1, kind="paper", text="Visible result", updated_at=1,
                               facets={"sensitivity": "public"}))
    for i in range(2001):
        catalog.upsert(IndexRecord(project="archive", source="researcher-primary", record_id=f"private-{i}",
                                   schema_version=1, kind="paper", text="Visible result", updated_at=i + 2,
                                   facets={"sensitivity": "private"}))
    agent = _build_fake_agent(pipeline)

    query = await agent._handlers["catalog_query"]({"project": "archive", "limit": 1})
    search = await agent._handlers["catalog_search"]({"project": "archive", "query_text": "Visible", "limit": 1})
    assert [row["record_id"] for row in query["rows"]] == ["old-public"]
    assert [row["record_id"] for row in search["rows"]] == ["old-public"]


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["agent", "mcp", "unknown", None])
async def test_catalog_reads_gate_stale_blob_cards_and_corpus_text(tmp_path, origin):
    from librarian_lib import IndexRecord

    pipeline, catalog = _pipeline_with_catalog(tmp_path)
    private = SimpleNamespace(title="Hidden title", content="Hidden body", status="ingested",
                              metadata={"sensitivity": "private", "url": "hidden-url"})
    summary = SimpleNamespace(title="Hidden summary", content='{"abstract": "hidden"}',
                              metadata={"parent_id": "private"})
    entries = {"private": private, "private_summary": summary}
    pipeline.knowledge = SimpleNamespace(get=entries.get)

    for record_id, kind, text, facets in (
        ("public", "paper", "Report open to everyone", {"sensitivity": "public"}),
        ("private", "idea", "Report with a hidden corpus title", {"title": private.title}),
        ("unmarked", "photo_description", "Report with no marker", {}),
        ("ocr:blob_a:1", "ocr_page", "Report with a hidden transcription",
         {"sensitivity": "public", "title": "Hidden scan", "source_blob": "blob_a", "page": 1}),
    ):
        ref = ({"skill": "blob_catalog_citation", "args": {"project": "archive", "record_id": record_id}}
               if kind == "ocr_page" else {"skill": "catalog_fetch", "args": {"record_id": record_id, "secret": "Hidden"}})
        catalog.upsert(IndexRecord(project="archive", source="researcher-primary", record_id=record_id,
                                   schema_version=1, kind=kind, text=text, facets=facets, ref=ref,
                                   mentions=["related-id"]))

    # A public card may still be indexed when its Store registration changes.
    async def request(**kwargs):
        assert kwargs["operation"] == "blob_metadata" and kwargs["args"] == {"blob_id": "blob_a"}
        return {"result": {"sensitivity": "private"}}

    agent = _build_fake_agent(pipeline, request=request)

    with _request_scope({"origin": origin, "trace_id": "trace"}, from_websocket=True) if origin else nullcontext():
        search = await agent._handlers["catalog_search"]({"project": "archive", "query_text": "Report"})
        projection = await agent._handlers["catalog_query"]({
            "project": "archive", "jmespath_expr": "[].{id: record_id, snippet: text, title: facets.title}",
        })
        exact = await agent._handlers["catalog_query"]({
            "project": "archive", "filters": {"record_id": "ocr:blob_a:1", "title": "a nonmatching guess"},
        })
        facet_guess = await agent._handlers["catalog_query"]({
            "project": "archive", "filters": {"title": "Hidden scan"},
        })
        secret_match = await agent._handlers["catalog_search"]({
            "project": "archive", "query_text": "hidden transcription",
        })
        since = await agent._handlers["list_since"]({"project": "archive", "since_ts": 0})
        fetch = await agent._handlers["catalog_fetch"]({"record_id": "private"})
        direct_summary = await agent._handlers["catalog_fetch"]({"record_id": "private_summary"})

    hits = {row["record_id"]: row for row in search["rows"]}
    projected = {row["id"]: row for row in projection["rows"]}
    assert hits["public"]["text"] == "Report open to everyone"
    assert projected["public"]["snippet"] == hits["public"]["text"]
    if origin == "agent":
        assert hits["ocr:blob_a:1"]["text"] == "Report with a hidden transcription"
        assert fetch["title"] == private.title and fetch["summary"] == {"abstract": "hidden"}
        assert direct_summary["content"] == summary.content
    else:
        assert set(hits) == set(projected) == {"public"}
        assert not facet_guess["rows"] and not secret_match["rows"]
        redacted, = exact["rows"]
        assert redacted["record_id"] == "ocr:blob_a:1" and redacted["facets"]["page"] == 1
        assert redacted["text"] is None and redacted["redacted"] == "private"
        assert "title" not in redacted["facets"] and "updated_at" not in redacted
        changed = {row["record_id"]: row for row in since["rows"] if row.get("redacted") == "private"}
        assert set(changed) == {"private", "ocr:blob_a:1", "unmarked"}
        assert changed["private"]["ref"] is None
        assert changed["ocr:blob_a:1"]["ref"]["args"] == {"record_id": "ocr:blob_a:1", "project": "archive"}
        for hit in changed.values():
            assert hit["schema_version"] == 1 and hit["updated_at"] > 0
            assert hit["mentions"] == ["related-id"] and hit["links"] == []
        for payload in (fetch, direct_summary):
            assert payload["redacted"] == "private"
            assert all(payload[key] is None for key in ("title", "content", "summary", "url"))


@pytest.mark.asyncio
async def test_catalog_stats(tmp_path):
    pipeline, catalog = _pipeline_with_catalog(tmp_path)
    agent = _build_fake_agent(pipeline)
    handler = agent._handlers["catalog_stats"]
    result = await handler({})
    assert result["total"] == 0


@pytest.mark.asyncio
async def test_list_since_requires_since_ts(tmp_path):
    pipeline, catalog = _pipeline_with_catalog(tmp_path)
    agent = _build_fake_agent(pipeline)
    handler = agent._handlers["list_since"]
    result = await handler({"project": "khonliang"})
    assert "error" in result


@pytest.mark.asyncio
async def test_list_since_returns_recent(tmp_path):
    pipeline, catalog = _pipeline_with_catalog(tmp_path)
    agent = _build_fake_agent(pipeline)

    from librarian_lib import IndexRecord

    catalog.upsert(
        IndexRecord(
            project="khonliang", source="researcher-primary", record_id="p1",
            schema_version=1, kind="paper", text="t",
        )
    )
    handler = agent._handlers["list_since"]
    result = await handler({"project": "khonliang", "since_ts": 0})
    assert result["count"] == 1


@pytest.mark.asyncio
async def test_catalog_mark_stale_requires_spec_object(tmp_path):
    pipeline, catalog = _pipeline_with_catalog(tmp_path)
    agent = _build_fake_agent(pipeline)
    handler = agent._handlers["catalog_mark_stale"]
    result = await handler({"project": "khonliang", "spec": "not-a-dict"})
    assert "error" in result


@pytest.mark.asyncio
async def test_catalog_mark_stale_bulk_flags_rows(tmp_path):
    pipeline, catalog = _pipeline_with_catalog(tmp_path)
    agent = _build_fake_agent(pipeline)

    from librarian_lib import IndexRecord

    catalog.upsert(
        IndexRecord(
            project="khonliang", source="researcher-primary", record_id="p1",
            schema_version=1, kind="paper", text="t",
        )
    )
    handler = agent._handlers["catalog_mark_stale"]
    result = await handler({"project": "khonliang", "spec": {"version": 2}})
    assert result["updated"] == 1


# ---------------------------------------------------------------------------
# catalog_fetch: the exact-id lookup an IndexRecord's `ref` points at.
# ---------------------------------------------------------------------------


def _pipeline_with_knowledge(entries: dict) -> Any:
    return SimpleNamespace(
        config={},
        knowledge=SimpleNamespace(get=lambda eid: entries.get(eid)),
    )


@pytest.mark.asyncio
async def test_catalog_fetch_requires_record_id():
    agent = _build_fake_agent(_pipeline_with_knowledge({}))
    handler = agent._handlers["catalog_fetch"]
    result = await handler({})
    assert "error" in result


@pytest.mark.asyncio
async def test_catalog_fetch_not_found():
    agent = _build_fake_agent(_pipeline_with_knowledge({}))
    handler = agent._handlers["catalog_fetch"]
    result = await handler({"record_id": "missing"})
    assert result["error"] == "not found"


@pytest.mark.asyncio
async def test_catalog_fetch_returns_entry_and_summary():
    import json as _json

    paper = SimpleNamespace(
        title="A Paper", content="raw body", metadata={"url": "https://x"}, status="distilled",
    )
    summary_entry = SimpleNamespace(content=_json.dumps({"abstract": "abs"}), metadata={"parent_id": "p1"})
    agent = _build_fake_agent(
        _pipeline_with_knowledge({"p1": paper, "p1_summary": summary_entry})
    )
    handler = agent._handlers["catalog_fetch"]
    result = await handler({"record_id": "p1"})
    assert result["title"] == "A Paper"
    assert result["summary"] == {"abstract": "abs"}
    # Summary present → raw content isn't duplicated into the response.
    assert result["content"] is None


@pytest.mark.asyncio
async def test_catalog_fetch_falls_back_to_content_without_summary():
    idea = SimpleNamespace(title="An Idea", content="idea body", metadata={"sensitivity": "public"}, status="ingested")
    agent = _build_fake_agent(_pipeline_with_knowledge({"idea1": idea}))
    handler = agent._handlers["catalog_fetch"]
    result = await handler({"record_id": "idea1"})
    assert result["summary"] is None
    assert result["content"] == "idea body"


# ---------------------------------------------------------------------------
# create_researcher_agent rebuilds the catalog with the REAL bus agent_id
# (codex P1: a config bus_agent_id that drifted from the actual --id, or was
# never set at all, must not leave the catalog mis-stamped under the
# "researcher-primary" default while the agent itself runs under a
# different id).
# ---------------------------------------------------------------------------


def test_create_researcher_agent_rebuilds_catalog_with_runtime_agent_id(monkeypatch, tmp_path):
    from researcher import agent as agent_mod

    fake_pipeline = SimpleNamespace(config={"db_path": str(tmp_path / "researcher.db")}, catalog=object())
    fake_server = object()
    fake_agent = type("FakeAgent", (), {})()
    fake_agent.register_skills = lambda: []
    fake_agent.version = "0.0.0"
    fake_agent.publish = AsyncMock()

    monkeypatch.setattr("researcher.pipeline.create_pipeline", lambda _p, *, caller: fake_pipeline)
    monkeypatch.setattr("researcher.server.create_research_server", lambda _pipe: fake_server)
    monkeypatch.setattr(agent_mod.BaseAgent, "from_mcp", staticmethod(lambda *a, **kw: fake_agent))
    monkeypatch.setattr(agent_mod, "_extend_with_native_handlers", lambda *a, **kw: None)

    agent_mod.create_researcher_agent(
        agent_id="researcher-secondary",
        bus_url="http://localhost:9999",
        config_path=str(tmp_path / "config.yaml"),
    )

    # A real SelfCatalog (not the placeholder object()) was rebuilt, stamped
    # with the actual runtime agent_id — not "researcher-primary" — even
    # though nothing in `fake_pipeline.config` set bus_agent_id.
    assert fake_pipeline.catalog is not None
    assert fake_pipeline.catalog.source == "researcher-secondary"
    assert fake_pipeline.catalog.owner_agent == "researcher-secondary"


def test_create_researcher_agent_skips_rebuild_when_catalog_disabled(monkeypatch, tmp_path):
    """A pipeline with catalog=None (no db_path, or lib not installed) stays None."""
    from researcher import agent as agent_mod

    fake_pipeline = SimpleNamespace(config={}, catalog=None)
    fake_agent = type("FakeAgent", (), {})()
    fake_agent.register_skills = lambda: []
    fake_agent.version = "0.0.0"
    fake_agent.publish = AsyncMock()

    monkeypatch.setattr("researcher.pipeline.create_pipeline", lambda _p, *, caller: fake_pipeline)
    monkeypatch.setattr("researcher.server.create_research_server", lambda _pipe: object())
    monkeypatch.setattr(agent_mod.BaseAgent, "from_mcp", staticmethod(lambda *a, **kw: fake_agent))
    monkeypatch.setattr(agent_mod, "_extend_with_native_handlers", lambda *a, **kw: None)

    agent_mod.create_researcher_agent(
        agent_id="researcher-primary",
        bus_url="http://localhost:9999",
        config_path=str(tmp_path / "config.yaml"),
    )
    assert fake_pipeline.catalog is None


# ---------------------------------------------------------------------------
# catalog_backfill: the operator-triggered one-time backfill skill.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_catalog_backfill_disabled_when_no_catalog():
    agent = _build_fake_agent(_pipeline_without_catalog())
    handler = agent._handlers["catalog_backfill"]
    result = await handler({})
    assert "error" in result


@pytest.mark.asyncio
async def test_catalog_backfill_delegates_to_pipeline(tmp_path):
    pipeline, catalog = _pipeline_with_catalog(tmp_path)
    pipeline.backfill_self_catalog = lambda: {
        "papers": 2, "ideas": 1, "skipped": 0, "errors": 0,
    }
    agent = _build_fake_agent(pipeline)
    handler = agent._handlers["catalog_backfill"]
    result = await handler({})
    assert result == {"papers": 2, "ideas": 1, "skipped": 0, "errors": 0}
