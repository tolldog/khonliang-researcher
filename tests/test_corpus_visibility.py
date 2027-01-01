import json
from contextlib import nullcontext

import pytest
import yaml
from khonliang.knowledge.store import KnowledgeEntry, Tier
from khonliang_bus.context import _request_scope

from researcher.pipeline import create_pipeline
from researcher.server import create_research_server
from researcher.synthesizer import Synthesizer


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["agent", "mcp", "unknown", None])
async def test_mcp_corpus_readers_use_only_visible_sources(tmp_path, monkeypatch, origin):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"db_path": str(tmp_path / "researcher.db"), "projects": {}}))
    pipeline = create_pipeline(str(config))
    for entry_id, phrase, source in (
        ("public", "Visible marker", "https://example.test/paper"),
        ("private", "Hidden marker", "/archive/notes.md"),
    ):
        title = f"Corpus topic: {phrase}"
        pipeline.knowledge.add(KnowledgeEntry(entry_id, Tier.IMPORTED, title, phrase, "research", source))
        pipeline.knowledge.add(KnowledgeEntry(
            f"{entry_id}_summary", Tier.DERIVED, title, json.dumps({"title": title, "abstract": phrase}),
            scope="research", tags=["summary"], metadata={"parent_id": entry_id},
        ))
        pipeline.triples.add(phrase, "covers", "corpus topic", source=f"paper:{entry_id}")
        pipeline.digest.record(summary=title, source="pipeline", metadata={"entry_id": entry_id})
    pipeline.knowledge.add(KnowledgeEntry(
        "idea", Tier.IMPORTED, "Public idea", "An idea about the corpus topic", scope="research",
        metadata={"sensitivity": "public", "papers_linked": ["public", "private"]},
    ))

    async def use_prompt(self, prompt):
        # Echo evidence actually sent to synthesis, not only the final result.
        return " / ".join(marker for marker in ("Visible marker", "Hidden marker") if marker in prompt)

    monkeypatch.setattr(Synthesizer, "_generate", use_prompt)
    server = create_research_server(pipeline)
    with _request_scope({"origin": origin, "trace_id": "trace"}, from_websocket=True) if origin else nullcontext():
        for name, args in (
            ("paper_context", {"query": "corpus topic", "detail": "full"}),
            ("paper_digest", {}),
            ("brief_idea", {"idea_id": "idea"}),
            ("synthesize_topic", {"topic": "corpus topic", "detail": "full"}),
            ("knowledge_search", {"query": "corpus topic", "scope": "research", "detail": "full"}),
            ("triple_query", {}),
        ):
            text = (await server.call_tool(name, args))[-1]["result"]
            assert "Visible marker" in text, name
            if origin == "agent":
                assert "Hidden marker" in text, name
            else:
                assert "Hidden marker" not in text, name
                assert "Some sources may be withheld." in text, name
        if origin != "agent":
            assert pipeline.knowledge.get("private").access_count == 0
            assert pipeline.knowledge.get("private_summary").access_count == 0
            for query in ("Hidden", "nonexistent"):
                text = (await server.call_tool("knowledge_search", {"query": query, "scope": "research"}))[-1]["result"]
                assert "hits=0" in text and text.endswith("Some sources may be withheld.")


@pytest.mark.asyncio
@pytest.mark.parametrize("sensitivity", [None, "public"])
async def test_plain_file_ingest_persists_sensitivity(tmp_path, sensitivity):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"db_path": str(tmp_path / "researcher.db"), "projects": {}}))
    pipeline = create_pipeline(str(config))
    source = tmp_path / "notes.md"
    source.write_text("# Local file title\nNotes")
    server = create_research_server(pipeline)
    args = {"path": str(source)}
    if sensitivity is not None:
        args["sensitivity"] = sensitivity
    with _request_scope({"origin": "agent"}, from_websocket=True) if sensitivity else nullcontext():
        result = (await server.call_tool("ingest_file", args))[-1]["result"]
    entry, = pipeline.knowledge.get_by_tier(Tier.IMPORTED)
    assert entry.metadata["sensitivity"] == (sensitivity or "private")
    assert ("Local file title" in result) == (sensitivity == "public")
    if sensitivity is None:
        rejected = (await server.call_tool("ingest_file", {**args, "sensitivity": "public"}))[-1]["result"]
        assert "Only a trusted origin" in rejected
        assert pipeline.knowledge.get(entry.id).metadata["sensitivity"] == "private"


@pytest.mark.asyncio
async def test_public_blob_visibility_reuses_store_classification_within_ttl(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"db_path": str(tmp_path / "researcher.db"), "projects": {}}))
    pipeline = create_pipeline(str(config))
    pipeline.knowledge.add(KnowledgeEntry(
        "blob_summary", Tier.DERIVED, "Visible blob evidence", "Regularly cited",
        metadata={"source_blob": "blob_public"},
    ))

    class Store:
        def __init__(self):
            self.calls = 0

        async def call(self, operation, args):
            assert operation == "blob_metadata" and args == {"blob_id": "blob_public"}
            self.calls += 1
            return {"sensitivity": "public"}

    store = Store()
    pipeline._origin_store = store
    server = create_research_server(pipeline)
    for query in ("Visible", "evidence"):
        text = (await server.call_tool("knowledge_search", {"query": query, "detail": "full"}))[-1]["result"]
        assert "Visible blob evidence" in text
    assert store.calls == 1


@pytest.mark.asyncio
async def test_new_caller_content_is_public_without_downgrading_private_ideas(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"db_path": str(tmp_path / "researcher.db"), "projects": {}}))
    pipeline = create_pipeline(str(config))
    server = create_research_server(pipeline)

    async def parse(_text):
        return {"success": True, "title": "Testing ideas"}

    async def extract(_entry_id, _text):
        return 0

    monkeypatch.setattr(pipeline.idea_parser, "handle", parse)
    monkeypatch.setattr(pipeline, "_extract_idea_triples", extract)
    await server.call_tool("knowledge_ingest", {"title": "Own note", "content": "Own content"})
    private = await pipeline.ingest_idea("Existing private idea", sensitivity="private")
    await server.call_tool("ingest_idea", {"text": "Existing private idea"})
    await server.call_tool("ingest_idea", {"text": "My new idea"})
    entries = {entry.content: entry for entry in pipeline.knowledge.get_by_tier(Tier.IMPORTED)}
    assert entries["Own content"].metadata["sensitivity"] == "public"
    assert entries["My new idea"].metadata["sensitivity"] == "public"
    assert entries["Existing private idea"].id == private
    assert entries["Existing private idea"].metadata["sensitivity"] == "private"
