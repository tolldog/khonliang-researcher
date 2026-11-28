"""Researcher paper publication, section retrieval and operator migration."""

import json
from unittest.mock import AsyncMock, Mock

import pytest
from click.testing import CliRunner

from khonliang.knowledge.store import EntryStatus, KnowledgeEntry, Tier
from khonliang_bus import store_client as store
from khonliang_bus.docindex import HeadingSegment
from researcher.cli import cli
from researcher.fetcher import ContentFormat, FetchResult
from researcher.pipeline import create_pipeline
from researcher.server import create_research_server
from test_brief_on import _get_registered_tool_fn


DOC = "doc_" + "a" * 24
VER = "ver_" + "b" * 24
REFS = {"document_id": DOC, "version_id": VER}
URL = "https://example.test/paper.md"
BODY = "# Methods\r\n\r\nCafé and 🦉, with \"quotes\".\r\n"


@pytest.fixture
def pipeline_store(tmp_path):
    config = tmp_path / "researcher.yaml"
    config.write_text("artifacts:\n  paper_project: papers\n")
    pipe = create_pipeline(str(config))
    fake = AsyncMock(spec=store.StoreClient)
    fake.artifact_create.return_value = {"id": "art_raw", **REFS}
    pipe.paper_documents.client = fake
    return pipe, fake


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt,media", [(ContentFormat.MARKDOWN, "text/markdown"), (ContentFormat.PDF, "text/plain")])
async def test_fetch_publishes_local_paper_body_and_records_confirmed_ids(pipeline_store, monkeypatch, fmt, media):
    pipe, fake = pipeline_store
    fetch = AsyncMock(return_value=FetchResult(URL, "Paper title", BODY, fmt))
    monkeypatch.setattr("researcher.pipeline.fetch_url", fetch)

    entry_id = await pipe.ingest_paper(URL)
    assert await pipe.ingest_paper(URL) == entry_id
    fake.artifact_create.assert_awaited_once()
    args = fake.artifact_create.await_args.kwargs
    assert args["content"] == BODY and args["content_type"] == media
    assert args["document"] == {
        "project": "papers", "owner": "researcher-primary", "title": "Paper title",
        "media_type": media, "source_locator": URL, "legacy_id": entry_id,
    }
    entry = pipe.knowledge.get(entry_id)
    assert entry.content == BODY and entry.status == EntryStatus.INGESTED
    assert {key: entry.metadata[key] for key in REFS} == REFS
    fetch.assert_awaited_once()


@pytest.mark.asyncio
async def test_supplied_paper_body_is_published_with_its_own_media_type(pipeline_store):
    pipe, fake = pipeline_store
    paper_url = "https://example.test/paper.pdf"
    entry_id = await pipe.ingest_url_with_body(paper_url, BODY, content_type="text/markdown")
    args = fake.artifact_create.await_args.kwargs
    assert args["document"]["media_type"] == "text/markdown"
    assert args["document"]["source_locator"] == paper_url
    assert args["content"] == BODY
    assert pipe.knowledge.get(entry_id).metadata["version_id"] == VER


@pytest.mark.asyncio
async def test_unconfirmed_store_write_does_not_mark_paper_ingested(pipeline_store, monkeypatch):
    pipe, fake = pipeline_store
    fake.artifact_create.side_effect = store.StoreUnavailable("ambiguous commit")
    monkeypatch.setattr("researcher.pipeline.fetch_url", AsyncMock(return_value=FetchResult(URL, "Paper", BODY)))

    with pytest.raises(store.StoreUnavailable):
        await pipe.ingest_paper(URL)
    assert pipe.knowledge.get_by_tier(Tier.IMPORTED) == []


@pytest.mark.asyncio
async def test_mcp_file_ingest_indexes_markdown(pipeline_store, tmp_path):
    pipe, fake = pipeline_store
    path = tmp_path / "paper.md"
    path.write_text("# Methods\n\nExtracted text.")
    tool = _get_registered_tool_fn(create_research_server(pipe), "ingest_file")

    result = await tool(path=str(path))
    entry_id = result.split("Entry ID: ")[1]
    fake.artifact_create.assert_awaited_once()
    args = fake.artifact_create.await_args.kwargs
    assert args["document"]["legacy_id"] == entry_id
    assert args["document"]["media_type"] == "text/markdown"
    assert pipe.knowledge.get(entry_id).metadata["version_id"] == VER


def test_cli_file_ingest_indexes_plain_text(pipeline_store, tmp_path):
    pipe, fake = pipeline_store
    path = tmp_path / "paper.txt"
    path.write_text("Extracted text.")

    result = CliRunner().invoke(cli, ["ingest-file", str(path)], obj={"pipeline": pipe})
    assert result.exit_code == 0, result.output
    entry_id = result.output.split("Entry ID: ")[1].strip()
    fake.artifact_create.assert_awaited_once()
    args = fake.artifact_create.await_args.kwargs
    assert args["document"]["legacy_id"] == entry_id
    assert args["document"]["media_type"] == "text/plain"
    assert pipe.knowledge.get(entry_id).metadata["version_id"] == VER


def _add_legacy_paper(pipe, entry_id="legacy-paper", *, tags=None, metadata=None):
    entry = KnowledgeEntry(
        id=entry_id, tier=Tier.IMPORTED, title="Legacy title", content=BODY * 1000,
        scope="research", source=URL, status=EntryStatus.DISTILLED,
        confidence=0.5, access_count=4, tags=["paper"] if tags is None else tags,
        metadata={"url": URL, "relevance_scores": {"sample": 0.75}, **(metadata or {})},
    )
    pipe.knowledge.add(entry)
    return entry


def test_cli_backfill_uses_stored_bytes_and_reuses_legacy_id_after_interruption(pipeline_store, monkeypatch):
    pipe, fake = pipeline_store
    entry = _add_legacy_paper(pipe)
    _add_legacy_paper(pipe, "other-entry", tags=["idea"])
    _add_legacy_paper(pipe, "already-indexed", metadata=REFS)
    fake.artifact_create.side_effect = [store.StoreUnavailable("lost response"), {"id": "art_raw", **REFS}]
    fetch = AsyncMock(side_effect=AssertionError("backfill must not fetch URLs"))
    monkeypatch.setattr("researcher.pipeline.fetch_url", fetch)
    runner = CliRunner()

    failed = runner.invoke(cli, ["backfill-paper-documents"], obj={"pipeline": pipe})
    assert failed.exit_code == 1 and "legacy-paper: unavailable: lost response" in failed.output
    assert pipe.knowledge.get(entry.id).metadata == entry.metadata
    success = runner.invoke(cli, ["backfill-paper-documents"], obj={"pipeline": pipe})
    assert success.exit_code == 0 and "Imported 1 paper documents" in success.output
    rerun = runner.invoke(cli, ["backfill-paper-documents"], obj={"pipeline": pipe})
    assert rerun.exit_code == 0 and "Imported 0 paper documents" in rerun.output
    assert fake.artifact_create.await_count == 2
    first, second = (call.kwargs for call in fake.artifact_create.await_args_list)
    assert first == second
    assert second["document"]["legacy_id"] == entry.id
    assert second["document"]["media_type"] == "text/markdown"
    assert second["content"] == entry.content
    expected = {**entry.to_dict(), "metadata": {**entry.metadata, **REFS}}
    assert pipe.knowledge.get(entry.id).to_dict() == expected
    assert "document_id" not in pipe.knowledge.get("other-entry").metadata
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_paper_context_searches_then_reads_only_the_pinned_section(pipeline_store, monkeypatch):
    pipe, fake = pipeline_store
    entry = _add_legacy_paper(pipe, metadata=REFS)
    handle = store.DocumentHandle(DOC, VER, 1, (HeadingSegment("Methods", 1, 1),), "a" * 64)
    fake.artifact_grep.return_value = store.IndexedGrep((store.IndexedSearchHit(handle, "Café", "Paper"),), False)
    fake.artifact_excerpt.return_value = store.SectionText(handle, 'a "quote" 🦉', 0, 14, "page-2")
    tool = _get_registered_tool_fn(create_research_server(pipe), "paper_context")
    monkeypatch.setattr(pipe, "get_paper_context", Mock(side_effect=AssertionError("must not load whole context")))
    monkeypatch.setattr(pipe.knowledge, "get", Mock(side_effect=AssertionError("must not load whole paper")))

    raw_search = await tool(query="method", detail="sections", entry_id=entry.id, limit=2, budget_chars=500)
    assert len(raw_search.encode("utf-8")) <= 500
    hit = json.loads(raw_search)["hits"][0]
    assert hit["snippet"] == "Café" and "body" not in hit
    assert hit["handle"]["document_id"] == DOC
    fake.artifact_grep.assert_awaited_once_with(
        mode="indexed", query="method", document_id=DOC, project="papers", limit=2, budget_chars=500,
    )
    fake.artifact_excerpt.assert_not_awaited()

    raw_section = await tool(
        query="", detail="sections", version_id=hit["handle"]["version_id"],
        path=hit["handle"]["heading_path"], budget_chars=600,
    )
    assert len(raw_section.encode("utf-8")) <= 600
    section = json.loads(raw_section)
    assert section["body"] == 'a "quote" 🦉' and section["cursor"] == "page-2"
    fake.artifact_excerpt.assert_awaited_once_with(
        mode="section", version_id=VER, project="papers", path=handle.heading_path,
        body_hash=None, cursor=None, budget_chars=600,
    )

    await tool(
        query="", detail="sections", entry_id=entry.id, body_hash=handle.body_hash,
        cursor=section["cursor"], budget_chars=600,
    )
    assert fake.artifact_excerpt.await_args.kwargs["cursor"] == "page-2"
    assert fake.artifact_excerpt.await_args.kwargs["version_id"] == VER
    fake.artifact_grep.assert_awaited_once()


@pytest.mark.asyncio
async def test_paper_context_never_clips_section_evidence_and_retains_old_details(pipeline_store):
    pipe, fake = pipeline_store
    tool = _get_registered_tool_fn(create_research_server(pipe), "paper_context")
    handle = store.DocumentHandle(DOC, VER, 0, (), "b" * 64)
    fake.artifact_excerpt.return_value = store.SectionText(handle, '"🦉"' * 200, 0, 1200, "page-2")
    result = await tool(query="", detail="sections", version_id=VER, path=[], budget_chars=80)
    assert result == '{"error":"budget"}'
    fake.artifact_excerpt.side_effect = store.StoreNotFound("section is missing")
    result = await tool(query="", detail="sections", version_id=VER, path=[], budget_chars=80)
    assert result == '{"error":"not_found"}'

    pipe.get_paper_context = Mock(return_value="[Paper] Detail")
    for detail in ("compact", "brief", "full"):
        assert await tool(query="topic", detail=detail) == "[Paper] Detail"
    assert pipe.get_paper_context.call_count == 3
    fake.artifact_grep.assert_not_awaited()
    assert fake.artifact_excerpt.await_count == 2
