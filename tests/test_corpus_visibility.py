import json
from contextlib import nullcontext

import pytest
import yaml
from khonliang.knowledge.store import KnowledgeEntry, KnowledgeStore, Tier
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
@pytest.mark.parametrize("origin", ["agent", "mcp", "unknown", None])
async def test_passages_of_private_sources_stay_hidden(tmp_path, origin):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"db_path": str(tmp_path / "researcher.db"), "projects": {}}))
    pipeline = create_pipeline(str(config))
    passage_ids = {}
    for entry_id, phrase, source, metadata in (
        ("public", "Visible marker", "https://example.test/paper", {}),
        # OCR'd family document: private through its source blob alone.
        ("private", "Hidden marker", "blob:scan", {"source_blob": "scan"}),
    ):
        entry = KnowledgeEntry(entry_id, Tier.IMPORTED, f"Zorblax {phrase}",
                               f"Zorblax finding. {phrase} in this paragraph.", "research", source,
                               metadata=metadata)
        pipeline.knowledge.add(entry)
        pipeline.sync_passages(entry)
        passage_ids[entry_id] = pipeline.passages.get_passages(entry_id)[0].passage_id
        pipeline.store_paper_triples(entry_id, [
            {"subject": "Zorblax", "predicate": "covers", "object": phrase,
             "passages": [passage_ids[entry_id]]},
        ], source_texts=(entry.content,))

    server = create_research_server(pipeline)
    with _request_scope({"origin": origin, "trace_id": "trace"}, from_websocket=True) if origin else nullcontext():
        expanded = (await server.call_tool("concept_expand", {"ids": "Zorblax"}))[-1]["result"]
        public = (await server.call_tool("get_passage", {"passage_id": passage_ids["public"]}))[-1]["result"]
        private = (await server.call_tool("get_passage", {"passage_id": passage_ids["private"]}))[-1]["result"]
        missing = (await server.call_tool("get_passage", {"passage_id": "nonexistent"}))[-1]["result"]

    assert "Visible marker" in expanded and "Visible marker" in public
    if origin == "agent":
        assert "Hidden marker" in expanded and "Hidden marker" in private
    else:
        assert "Hidden marker" not in expanded and passage_ids["private"] not in expanded
        assert expanded.endswith("Some sources may be withheld.")
        # Indistinguishable from an id that does not exist.
        assert private == missing.replace("nonexistent", passage_ids["private"])

    pipeline.knowledge.add(KnowledgeEntry("fresh", Tier.IMPORTED, "Fresh", "Fresh paragraph.", "research",
                                          "https://example.test/fresh", tags=["paper"],
                                          metadata={"url": "https://example.test/fresh"}))
    with _request_scope({"origin": origin, "trace_id": "trace"}, from_websocket=True) if origin else nullcontext():
        backfill = (await server.call_tool("backfill_passages", {}))[-1]["result"]
    assert bool(pipeline.passages.get_passages("fresh")) == (origin == "agent"), backfill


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


def test_startup_backfills_legacy_public_metadata_once(tmp_path):
    db_path = str(tmp_path / "researcher.db")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"db_path": db_path, "projects": {}}))
    store = KnowledgeStore(db_path)
    for entry_id, scope, source, tags, metadata in (
        ("idea", "research", "idea", ["idea"], {}),
        ("cap", "capability", "codebase_scan", ["capability"], {}),
        ("repo_example", "registry", "registry", ["repo"], {}),
        ("no-override", "research", "idea", ["idea"], {"sensitivity": "private"}),
        ("derived-blob", "research", "idea", ["idea"], {"source_blob": "blob_example"}),
        ("local-file", "research", "/local/file", ["paper"], {}),
    ):
        store.add(KnowledgeEntry(entry_id, Tier.IMPORTED, entry_id, "body", scope, source,
                                 tags=tags, metadata=metadata))
    create_pipeline(str(config))
    assert all(store.get(key).metadata["sensitivity"] == "public" for key in ("idea", "cap", "repo_example"))
    assert store.get("no-override").metadata["sensitivity"] == "private"
    assert "sensitivity" not in store.get("derived-blob").metadata
    assert "sensitivity" not in store.get("local-file").metadata
    store.add(KnowledgeEntry("late", Tier.IMPORTED, "late", "body", tags=["idea"]))
    create_pipeline(str(config))
    assert "sensitivity" not in store.get("late").metadata


@pytest.mark.asyncio
async def test_untrusted_search_keeps_repo_and_language_tokens(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"db_path": str(tmp_path / "researcher.db"), "projects": {}}))
    pipeline = create_pipeline(str(config))
    for entry_id, title in (("repo", "owner/repo"), ("language", "C++ guide")):
        pipeline.knowledge.add(KnowledgeEntry(entry_id, Tier.IMPORTED, title, "public evidence",
                                               metadata={"sensitivity": "public"}))
    server = create_research_server(pipeline)
    for query, title in (("owner/repo", "owner/repo"), ("C++", "C++ guide")):
        text = (await server.call_tool("knowledge_search", {"query": query, "detail": "full"}))[-1]["result"]
        assert title in text and "public evidence" in text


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
