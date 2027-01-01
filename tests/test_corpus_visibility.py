import json

import pytest
import yaml
from khonliang.knowledge.store import KnowledgeEntry, Tier
from khonliang_bus.context import RequestContext, _request_context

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
    token = _request_context.set(RequestContext("trace", None, origin, None) if origin else None)
    try:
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
                assert "Private sources withheld: 1." in text, name
    finally:
        _request_context.reset(token)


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
    result = (await server.call_tool("ingest_file", args))[-1]["result"]
    entry, = pipeline.knowledge.get_by_tier(Tier.IMPORTED)
    assert entry.metadata["sensitivity"] == (sensitivity or "private")
    assert ("Local file title" in result) == (sensitivity == "public")
