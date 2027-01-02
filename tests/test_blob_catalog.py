import asyncio
import base64
import struct
from contextlib import asynccontextmanager, nullcontext

import aiohttp
import pytest
from khonliang_bus.context import _request_scope

from researcher.blob_catalog import BlobCatalog, BlobIndexError
from researcher.ocr import _ollama_slot

librarian_lib = pytest.importorskip("librarian_lib")

BLOB = "blob_synthetic"
OTHER_BLOB = "blob_second"
PROJECT = "archive"
PAGE_PATH = [{"label": "Page 1", "level": 1, "ordinal": 1}]
OCR_TEXT = "Synthetic ledger records basket weaving"
PHOTO_TEXT = "Inferred photo leads: a brass telescope on a table"


class FakeBus:
    def __init__(self):
        self.linked = True
        self.photo = True
        self.page_text = OCR_TEXT
        self.ocr_version = "v_ocr_1"
        self.body_hash = "body_1"
        self.store_reads = []
        self.embedding_model = "nomic-embed-text"
        self.spec_fetches = 0
        self.spec_unavailable = False
        self.first_unavailable = False
        self.second_visible = False
        self.sensitivity = "private"
        self.location = {"url": "http://localhost/view/blob", "path": "/not/returned"}

    async def request(self, *, operation, args, timeout, agent_id=None, agent_type=None):
        if operation == "get_catalog_spec":
            assert agent_type == "librarian"
            self.spec_fetches += 1
            if self.spec_unavailable:
                return {"result": {"error": "temporarily unavailable"}}
            return {"result": {"version": 2, "embedding_model": self.embedding_model, "embedding_dims": 2}}
        assert agent_id == "store-primary"
        self.store_reads.append((operation, args.copy()))
        if operation == "blob_search":
            assert args["project"] == PROJECT
            hits = [{"blob_id": BLOB}, {"blob_id": BLOB}] if self.linked else []
            if self.second_visible:
                hits.append({"blob_id": OTHER_BLOB})
            return {"result": {"hits": hits, "truncated": False}}
        if operation == "blob_metadata":
            if args["blob_id"] == OTHER_BLOB:
                return {"result": {"registrations": [{"project": PROJECT, "document_id": "doc_second"}],
                                   "sensitivity": "private", "extractions": [], "derived": [{
                                       "project": PROJECT, "document_id": "doc_second_photo", "kind": "photo_description",
                                       "artifact_id": "art_second_photo", "version_id": "v_second_photo", "model": "gemma4:12b",
                                   }]}}
            assert args["blob_id"] == BLOB
            if self.first_unavailable:
                return {"result": {"error": {"code": "unavailable", "message": "temporarily unavailable"}}}
            registration = {"project": PROJECT, "document_id": "doc_ocr", "title": "Synthetic ledger"}
            description = {"project": PROJECT, "document_id": "doc_photo", "kind": "photo_description",
                           "artifact_id": "art_photo", "version_id": "v_photo", "model": "gemma4:12b"}
            return {"result": {"registrations": [registration] if self.linked else [],
                               "sensitivity": self.sensitivity,
                               "extractions": [{"document_id": "doc_ocr", "version_id": self.ocr_version,
                                                "model": "glm-ocr:q8_0"}],
                               "derived": [description, {**description, "document_id": "other_doc", "project": "other"}]
                               if self.photo else []}}
        if operation == "blob_locate":
            assert args == {"blob_id": BLOB}
            return {"result": self.location}
        if operation == "artifact_excerpt":
            assert args["document_id"] == "doc_ocr" and args["version_id"] == self.ocr_version
            assert args["project"] == PROJECT
            handle = {"document_id": "doc_ocr", "version_id": self.ocr_version, "heading_path": PAGE_PATH,
                      "ordinal": 1, "body_hash": self.body_hash}
            if args["mode"] == "outline":
                return {"result": {"sections": [{"heading": "Page 1", "body_bytes": len(self.page_text), **handle}],
                                   "cursor": None}}
            assert args["path"] == PAGE_PATH and args["body_hash"] == self.body_hash
            return {"result": {"body": self.page_text, "handle": handle}}
        if operation == "artifact_get":
            if args["id"] == "art_second_photo":
                return {"result": {"text": "A copper microscope beside a candle"}}
            assert args["id"] == "art_photo"
            return {"result": {"text": PHOTO_TEXT + "\n\n## Structured leads\n\n```json\n{}\n```\n"}}
        pytest.fail(f"Unexpected request: {operation}")


@pytest.fixture
def index(tmp_path):
    catalog = librarian_lib.SelfCatalog(str(tmp_path / "catalog.db"), source="researcher-primary",
                                        owner_agent="researcher-primary")
    bus = FakeBus()
    return BlobCatalog(catalog, bus.request, {"projects": [PROJECT]}), bus


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["agent", "mcp", "unknown", None])
async def test_catalog_indexes_both_sources_and_resolves_pinned_citations(index, origin):
    owner, bus = index
    await owner.sweep_project(PROJECT)
    ocr_row, = owner.catalog.search(PROJECT, "basket weaving")["rows"]
    photo_row, = owner.catalog.search(PROJECT, "brass telescope")["rows"]
    assert not owner.catalog.search("other", "brass telescope")["rows"]
    assert ocr_row["facets"]["source_blob"] == photo_row["facets"]["source_blob"] == BLOB
    assert ocr_row["kind"] == "ocr_page" and photo_row["kind"] == "photo_description"
    assert photo_row["text"] == PHOTO_TEXT
    assert photo_row["ref"]["skill"] == "blob_catalog_citation"
    bus.store_reads.clear()
    with _request_scope({"origin": origin, "trace_id": "trace"}, from_websocket=True) if origin else nullcontext():
        photo_cite = await owner.citation(**photo_row["ref"]["args"])
        ocr_cite = await owner.citation(**ocr_row["ref"]["args"])
    assert (photo_cite["blob_id"], photo_cite["artifact_id"], photo_cite["version_id"]) == (BLOB, "art_photo", "v_photo")
    assert (ocr_cite["blob_id"], ocr_cite["page"]) == (BLOB, 1)
    if origin == "agent":
        assert photo_cite["url"] == "http://localhost/view/blob"
        assert ocr_cite["handle"]["version_id"] == "v_ocr_1" and ocr_cite["excerpt"] == OCR_TEXT
    else:
        for citation in (photo_cite, ocr_cite):
            assert citation["redacted"] == "private" and citation["url"] is None and citation["excerpt"] is None
            assert "handle" not in citation
        assert [name for name, _ in bus.store_reads] == ["blob_metadata", "blob_metadata"]
    bus.store_reads.clear()
    await owner.sweep_project(PROJECT)
    reads = [name for name, args in bus.store_reads if name == "artifact_get" or args.get("mode") == "section"]
    assert not reads


@pytest.mark.asyncio
@pytest.mark.parametrize(("location", "code"), [
    ({"url": None}, "forbidden"),
    ({}, "forbidden"),
    ({"error": {"code": "not_found", "message": "No such blob"}}, "not_found"),
    ({"error": {"code": "forbidden", "message": "Blob is not accessible"}}, "forbidden"),
])
async def test_citation_returns_location_error_without_fetching_evidence(index, location, code):
    owner, bus = index
    bus.sensitivity = "public"
    bus.location = location
    await owner.refresh_blob(PROJECT, BLOB)
    row, = owner.catalog.search(PROJECT, "basket weaving")["rows"]
    bus.store_reads.clear()
    with _request_scope({"origin": "mcp"}, from_websocket=True):
        result = await owner.citation(**row["ref"]["args"])
    assert result["error"]["code"] == code
    assert [name for name, _ in bus.store_reads] == ["blob_metadata", "blob_locate"]


@pytest.mark.asyncio
async def test_untrusted_public_citation_needs_only_url_and_evidence_reads(index):
    owner, bus = index
    bus.sensitivity = "public"
    bus.location = {"url": "http://localhost/view/public"}
    await owner.refresh_blob(PROJECT, BLOB)
    ocr_row, = owner.catalog.search(PROJECT, "basket weaving")["rows"]
    photo_row, = owner.catalog.search(PROJECT, "brass telescope")["rows"]
    with _request_scope({"origin": "mcp"}, from_websocket=True):
        ocr_cite = await owner.citation(**ocr_row["ref"]["args"])
        photo_cite = await owner.citation(**photo_row["ref"]["args"])
    assert ocr_cite["url"] == photo_cite["url"] == bus.location["url"]
    assert ocr_cite["excerpt"] == OCR_TEXT
    assert PHOTO_TEXT in photo_cite["excerpt"]


@pytest.mark.asyncio
async def test_refresh_replaces_ocr_and_removes_deleted_photo_then_unlinked_blob(index):
    owner, bus = index
    await owner.refresh_blob(PROJECT, BLOB)
    bus.ocr_version, bus.body_hash, bus.page_text = "v_ocr_2", "body_2", "Synthetic ledger of metal engravings"
    bus.photo = False
    refreshed = await owner.refresh_blob(PROJECT, BLOB)
    assert refreshed == {"indexed": 1, "removed": 1}
    assert not owner.catalog.search(PROJECT, "basket")["rows"]
    assert not owner.catalog.search(PROJECT, "telescope")["rows"]
    row, = owner.catalog.search(PROJECT, "engravings")["rows"]
    assert row["facets"]["version_id"] == "v_ocr_2"
    bus.linked = False
    with pytest.raises(BlobIndexError, match="no longer registered"):
        await owner.citation(**row["ref"]["args"])
    await owner.sweep_project(PROJECT)
    assert not owner.catalog.search(PROJECT, "engravings")["rows"]


@pytest.mark.asyncio
async def test_failed_blob_preserves_existing_cards_and_does_not_block_next_blob(index):
    owner, bus = index
    await owner.sweep_project(PROJECT)
    bus.store_reads.clear()
    bus.first_unavailable = bus.second_visible = True
    await owner.sweep_project(PROJECT)
    assert owner.catalog.search(PROJECT, "basket weaving")["rows"][0]["facets"]["source_blob"] == BLOB
    assert owner.catalog.search(PROJECT, "brass telescope")["rows"][0]["facets"]["source_blob"] == BLOB
    assert owner.catalog.search(PROJECT, "copper microscope")["rows"][0]["facets"]["source_blob"] == OTHER_BLOB
    metadata_reads = [args["blob_id"] for operation, args in bus.store_reads if operation == "blob_metadata"]
    assert metadata_reads == [BLOB, OTHER_BLOB]


@pytest.fixture
def fake_embeddings(monkeypatch):
    requests = []

    class Response:
        status = 200

        def __init__(self, vectors):
            self.vectors = vectors

        async def json(self):
            return {"embeddings": self.vectors}

    @asynccontextmanager
    async def post(session, url, *, json, allow_redirects):
        assert url == "http://127.0.0.1:11434/api/embed" and not allow_redirects
        assert json["model"] == "nomic-embed-text"
        inputs = json["input"]
        requests.append(inputs)
        yield Response([[1.0, 0.0] if "telescope" in text or text.startswith("search_query:") else [0.0, 1.0]
                        for text in inputs])

    monkeypatch.setattr(aiohttp.ClientSession, "post", post)
    return requests


@pytest.mark.asyncio
async def test_local_encoder_drains_catalog_and_returns_compatible_query_vector(index, fake_embeddings):
    owner, _ = index
    await owner.sweep_project(PROJECT)
    assert await owner.fill_embeddings() == 2
    assert not owner.catalog.pending_embeddings()
    query = await owner.query_vector("equipment for stargazing")
    assert struct.unpack("<2f", base64.b64decode(query["query_vector"])) == (1.0, 0.0)
    assert set(fake_embeddings[0]) == {"search_document: " + OCR_TEXT, "search_document: " + PHOTO_TEXT}
    assert fake_embeddings[1] == ["search_query: equipment for stargazing"]
    assert await owner.fill_embeddings() == 0 and len(fake_embeddings) == 2


@pytest.mark.asyncio
async def test_cycle_refreshes_spec_once_and_embeds_with_cached_spec_during_outage(index, fake_embeddings):
    owner, bus = index
    owner.embedding_batch_size = 1
    owner.catalog.upsert(librarian_lib.IndexRecord(
        project="different", source="researcher-primary", record_id="before", kind="paper",
        schema_version=1, text="Another pending catalog card",
    ))
    await owner._run_cycle()
    assert bus.spec_fetches == 1 and len(fake_embeddings) == 3
    row, = owner.catalog.query("different")["rows"]
    assert row["spec_version"] == 2 and row["embedding_status"] == "ready"

    bus.spec_unavailable = True
    bus.second_visible = True
    await owner._run_cycle()
    assert bus.spec_fetches == 2 and len(fake_embeddings) == 4
    assert owner.catalog.spec.version == 2 and not owner.catalog.pending_embeddings()


@pytest.mark.asyncio
async def test_interactive_queries_overtake_queued_ocr_without_preempting_current_work():
    admitted = []

    async def compete(label, priority, ready):
        ready.set()
        async with _ollama_slot(priority=priority):
            admitted.append(label)

    tasks = []
    async with _ollama_slot():
        for label, priority in [("ocr one", False), ("first query", True), ("ocr two", False), ("second query", True)]:
            ready = asyncio.Event()
            tasks.append(asyncio.create_task(compete(label, priority, ready)))
            await ready.wait()
        assert not admitted
    await asyncio.gather(*tasks)
    assert admitted == ["first query", "second query", "ocr one", "ocr two"]


@pytest.mark.asyncio
async def test_catalog_vector_search_can_discover_photo_without_keyword_overlap(index, fake_embeddings):
    pytest.importorskip("sqlite_vec")
    owner, _ = index
    await owner.sweep_project(PROJECT)
    await owner.fill_embeddings()
    vector = base64.b64decode((await owner.query_vector("equipment for stargazing"))["query_vector"])
    result = owner.catalog.search(PROJECT, "equipment for stargazing", limit=1, query_vector=vector)
    assert result["mode"] == "vector"
    assert result["rows"][0]["kind"] == "photo_description" and result["rows"][0]["facets"]["source_blob"] == BLOB


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["unverified-embedding", "example:cloud", "example:10b-cloud"])
async def test_nonlocal_spec_model_is_never_dispatched(index, fake_embeddings, model):
    owner, bus = index
    owner.local_models = frozenset({"nomic-embed-text", "example:cloud", "example:10b-cloud"})
    bus.embedding_model = model
    with pytest.raises(BlobIndexError, match="trusted local embedding allowlist"):
        await owner.query_vector("private archive text")
    assert not fake_embeddings
