import asyncio
import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

import fitz
import pytest
from PIL import Image, ImageDraw

from researcher.agent import _extend_with_native_handlers
from researcher.fetcher import fetch_url
from researcher.ocr import OCR, PROMPT_VERSION


DOCUMENT_ID = "doc_scan"
CAPTURED_AT = "2026-12-31T00:00:00+00:00"


@pytest.fixture
def scan(tmp_path):
    def make(page_count=1):
        image = Image.new("L", (200, 150), "white")
        draw = ImageDraw.Draw(image)
        for y in (25, 40, 55):
            for x in range(20, 140, 10):
                draw.rectangle((x, y, x + 6, y + 9), fill=0)
        data = io.BytesIO()
        image.save(data, "PNG")
        path = tmp_path / "store-cache" / "stored.pdf"
        path.parent.mkdir()
        with fitz.open() as doc:
            xref = 0
            for _ in range(page_count):
                page = doc.new_page(width=200, height=150)
                xref = (page.insert_image(page.rect, xref=xref) if xref else
                        page.insert_image(page.rect, stream=data.getvalue()))
            doc.save(path)
        return path

    return make


class FakeStore:
    def __init__(self, path):
        self.path = path
        self.content = path.read_bytes()
        self.sha256 = hashlib.sha256(self.content).hexdigest()
        self.blob_id = "blob_" + self.sha256[:24]
        self.calls = []
        self.pages = {}
        self.version = 0

    def sections(self):
        return [
            {"page_no": page, "ordinal": i, "body_hash": hashlib.sha256(row["text"].encode()).hexdigest()}
            for i, (page, row) in enumerate(sorted(self.pages.items()))
        ]

    async def request(self, *, agent_id, operation, args):
        assert agent_id == "store-primary"
        self.calls.append((operation, args))
        if operation == "blob_locate":
            assert args.get("blob_id") == self.blob_id or args.get("document_id") == DOCUMENT_ID
            result = {"blob_id": self.blob_id, "path": str(self.path), "mime": "application/pdf",
                      "sha256": self.sha256, "size": len(self.content), "url": "http://127.0.0.1/blob"}
            if "version_id" in args or "document_id" in args:
                result["document_id"] = DOCUMENT_ID
        elif operation == "blob_put":
            if "path" in args:
                assert Path(args["path"]).read_bytes() == self.content
            result = {"blob_id": self.blob_id, "document_id": DOCUMENT_ID, "sha256": self.sha256}
        elif operation == "doc_extraction_get":
            pages = [self.pages[p] for p in args["pages"] if p in self.pages]
            if not pages:
                result = {"error": {"code": "not_found", "message": "no pages"}}
            else:
                result = {"document_id": DOCUMENT_ID, "version_id": f"v{self.version}",
                          "created_at": CAPTURED_AT, "model": "glm-ocr:q8_0", "pages": pages,
                          "sections": [s for s in self.sections() if s["page_no"] in args["pages"]]}
        elif operation == "doc_publish_extraction":
            self.pages.update((row["page_no"], row) for row in args["pages"])
            self.version += 1
            result = {"document_id": DOCUMENT_ID, "version_id": f"v{self.version}", "sections": self.sections()}
        else:
            raise AssertionError(operation)
        return {"result": result}


def agent_with_store(service, store, monkeypatch, entries=None):
    async def publish(*_):
        pass

    agent = SimpleNamespace(register_skills=lambda: [], _handlers={}, publish=publish)
    monkeypatch.setattr(agent, "request", store.request, raising=False)
    knowledge = SimpleNamespace(add=(entries if entries is not None else []).append)
    _extend_with_native_handlers(agent, SimpleNamespace(ocr=service, knowledge=knowledge, config={}))
    return agent


@pytest.fixture
def inference(monkeypatch):
    calls = []

    async def generate(self, session, image, mode):
        calls.append(mode)
        return "Synthetic archive text"

    monkeypatch.setattr(OCR, "_generate", generate)
    return calls


@pytest.mark.asyncio
async def test_blob_page_verifies_and_publishes(tmp_path, scan, monkeypatch, inference):
    store = FakeStore(scan())
    service = OCR(cache_dir=tmp_path / "cache", dpi=72, allowed_roots=[tmp_path / "documents"])
    agent = agent_with_store(service, store, monkeypatch)
    result = await agent._handlers["ocr_page"]({"blob_id": store.blob_id, "page_no": 1})
    assert (result["document_id"], result["version_id"], result["text"]) == (
        DOCUMENT_ID, "v1", "Synthetic archive text",
    )
    assert result["section"] == {"ordinal": 0, "body_hash": store.sections()[0]["body_hash"]}
    locate, get, publish = store.calls
    assert locate == ("blob_locate", {"blob_id": store.blob_id})
    extract = {"blob_id": store.blob_id, "extractor": "glm-ocr", "extractor_version": f"q8_0:{PROMPT_VERSION}"}
    assert get == ("doc_extraction_get", {**extract, "pages": [1]})
    assert publish == ("doc_publish_extraction", {**extract, "model": "glm-ocr:q8_0", "pages": [
        {"page_no": 1, "text": "Synthetic archive text", "confidence": 0.9,
         "needs_review": False, "script_hint": result["script_hint"]},
    ]})
    assert inference == ["text"]


@pytest.mark.asyncio
async def test_blob_with_mismatched_sha_is_not_transcribed(tmp_path, scan, monkeypatch, inference):
    store = FakeStore(scan())
    store.path.write_bytes(store.content + b"changed")
    agent = agent_with_store(OCR(cache_dir=tmp_path / "cache"), store, monkeypatch)
    result = await agent._handlers["ocr_document"]({"blob_id": store.blob_id})
    assert "SHA-256 mismatch" in result["error"]
    assert [op for op, _ in store.calls] == ["blob_locate"]
    assert not inference


@pytest.mark.asyncio
async def test_cached_document_version_reuses_page_without_local_cache(tmp_path, scan, monkeypatch, inference):
    store = FakeStore(scan())
    store.version = 7
    store.pages[1] = {"page_no": 1, "text": "Already transcribed", "confidence": 0.5,
                      "needs_review": True, "script_hint": "handwritten", "review_reason": "Check source"}
    agent = agent_with_store(OCR(cache_dir=tmp_path / "fresh", dpi=72), store, monkeypatch)
    args = {"document_id": DOCUMENT_ID, "version_id": "source-v4"}
    result = await agent._handlers["ocr_page"]({**args, "page_no": 1})
    assert result["text"] == "Already transcribed"
    assert result["needs_review"] and result["cached"] and result["review_reason"] == "Check source"
    assert result["page_size"] == {"width": 200, "height": 150, "unit": "px"}
    assert (result["document_id"], result["version_id"], result["created_at"]) == (DOCUMENT_ID, "v7", CAPTURED_AT)
    assert store.calls == [
        ("blob_locate", args),
        ("doc_extraction_get", {"document_id": DOCUMENT_ID, "extractor": "glm-ocr",
                               "extractor_version": f"q8_0:{PROMPT_VERSION}", "pages": [1]}),
    ]
    assert not inference


@pytest.mark.asyncio
async def test_stored_pdf_pages_accumulate_and_fill_only_missing_pages(tmp_path, scan, monkeypatch, inference):
    store = FakeStore(scan(25))
    store.pages[2] = {"page_no": 2, "text": "Manually reviewed page", "needs_review": False}
    agent = agent_with_store(OCR(cache_dir=tmp_path / "cache", dpi=72), store, monkeypatch)
    ocr_document = agent._handlers["ocr_document"]
    first = await ocr_document({"blob_id": store.blob_id})
    assert (first["start_page"], first["end_page"], first["next_start_page"], first["total_pages"]) == (1, 20, 21, 25)
    assert first["truncated"] and "sidecar_path" not in first
    assert [row["page_no"] for row in first["pages"]] == list(range(1, 21))
    assert first["pages"][1]["text"] == "Manually reviewed page"
    assert first["pages"][1]["section"]["ordinal"] == 1
    second = await ocr_document({"blob_id": store.blob_id, "start_page": first["next_start_page"]})
    assert (second["start_page"], second["end_page"], second["next_start_page"]) == (21, 25, None)
    assert not second["truncated"] and second["version_id"] != first["version_id"]
    assert [row["page_no"] for row in second["pages"]] == list(range(21, 26))
    published = [[row["page_no"] for row in args["pages"]] for op, args in store.calls
                 if op == "doc_publish_extraction"]
    assert published == [[1, *range(3, 21)], list(range(21, 26))]
    assert sorted(store.pages) == list(range(1, 26))
    assert inference == ["text"]  # identical scans also reuse the existing local inference cache


@pytest.mark.asyncio
async def test_local_scan_ingest_registers_original_and_persists_extraction_ids(tmp_path, scan, monkeypatch, inference):
    store = FakeStore(scan())
    source = tmp_path / "documents" / "original.pdf"
    source.parent.mkdir()
    source.write_bytes(store.content)
    entries = []
    service = OCR(cache_dir=tmp_path / "cache", dpi=72, allowed_roots=[source.parent])
    agent = agent_with_store(service, store, monkeypatch, entries)
    job = await agent._handlers["ingest_file_async"]({"path": str(source), "sensitivity": "public"})
    await asyncio.gather(*agent._ingest_tasks)
    assert (await agent._handlers["ingest_status"]({"job_id": job["job_id"]}))["phase"] == "done"
    entry, = entries
    assert (entry.metadata["blob_id"], entry.metadata["document_id"], entry.metadata["version_id"]) == (
        store.blob_id, DOCUMENT_ID, "v1",
    )
    (op, put), (locate, target), _, (publish, extraction) = store.calls
    assert op == "blob_put" and put["path"] == str(source) and put["kind"] == "pdf" and put["sensitivity"] == "public"
    assert (locate, target) == ("blob_locate", {"blob_id": store.blob_id})
    assert publish == "doc_publish_extraction" and extraction["document_id"] == DOCUMENT_ID
    assert "Synthetic archive text" in entry.content


@pytest.mark.asyncio
@pytest.mark.parametrize("authenticated", [False, True])
async def test_remote_scan_refetches_or_stages_according_to_request_auth(
    tmp_path, scan, monkeypatch, inference, authenticated,
):
    store = FakeStore(scan())
    service = OCR(cache_dir=tmp_path / "cache", dpi=72, staging_dir=tmp_path / "staging")
    agent_with_store(service, store, monkeypatch)
    url = "https://example.test/archive.pdf"

    class Download:
        status = 200
        headers = {"Content-Type": "application/pdf"}
        request_info = SimpleNamespace(headers={"Cookie": "synthetic-cookie"} if authenticated else {})

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        def raise_for_status(self):
            pass

        async def read(self):
            return store.content

        def get(self, request_url, **_):
            assert request_url == url
            return self

    # The fake session also supports the lifecycle expected by OCR; the
    # inference fixture stubs POSTs to the model.
    monkeypatch.setattr("researcher.fetcher.aiohttp.ClientSession", lambda **_: Download())
    result = await fetch_url(url, ocr=service)
    assert result.metadata["version_id"] == "v1"
    op, args = store.calls[0]
    assert op == "blob_put" and args["sensitivity"] == "private"
    if authenticated:
        staged = Path(args["path"])
        assert staged.parent == service.staging_dir
        assert not staged.exists() and "url" not in args
    else:
        assert args["url"] == url and "path" not in args
        assert not service.staging_dir.exists()
