import asyncio
import hashlib
import io
import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import fitz
import pytest
from khonliang_bus.context import _request_scope, origin_is_trusted
from PIL import Image, ImageDraw

from researcher import ocr as ocr_module
from researcher.agent import _extend_with_native_handlers
from researcher.fetcher import fetch_url
from researcher.ocr import OCR, OCRError, PROMPT_VERSION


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
        self.sensitivity = "public"
        self.location_result = None
        self.publish_error = None

    def sections(self):
        return [
            {"page_no": page, "ordinal": i, "body_hash": hashlib.sha256(row["text"].encode()).hexdigest()}
            for i, (page, row) in enumerate(sorted(self.pages.items()))
        ]

    async def request(self, *, agent_id, operation, args, timeout):
        assert agent_id == "store-primary"
        if operation in {"blob_put", "doc_publish_extraction"}:
            assert timeout >= 600
        self.calls.append((operation, args))
        if operation == "blob_locate":
            assert args.get("blob_id") == self.blob_id or args.get("document_id") == DOCUMENT_ID
            if self.location_result is not None:
                return {"result": self.location_result}
            result = {"blob_id": self.blob_id, "path": str(self.path), "mime": "application/pdf",
                      "sha256": self.sha256, "size": len(self.content), "url": "http://127.0.0.1/blob"}
            if "version_id" in args or "document_id" in args:
                result["document_id"] = DOCUMENT_ID
            result["sensitivity"] = self.sensitivity
            if self.sensitivity == "private" and not origin_is_trusted():
                result.update(path=None, url=None, redacted="private",
                              error={"code": "forbidden", "message": "private blob"})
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
            if self.publish_error is not None:
                return {"result": {"error": {"code": self.publish_error, "message": "Store refused extraction"}}}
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
    _extend_with_native_handlers(agent, SimpleNamespace(
        ocr=service, knowledge=knowledge, config={}, sync_passages=lambda entry: None,
    ))
    return agent


@pytest.fixture
def inference(monkeypatch):
    calls = []

    async def generate(self, session, image, mode, *, options=None):
        calls.append(mode)
        return "Synthetic archive text", None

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
        {"page_no": 1, "text": "Synthetic archive text", "confidence": None,
         "low_confidence_words": [], "needs_review": False, "script_hint": result["script_hint"]},
    ]})
    assert inference == ["text"]


@pytest.mark.asyncio
async def test_rotation_preserves_legacy_key_and_separates_store_extraction(tmp_path, scan, monkeypatch, inference):
    store = FakeStore(scan())
    pages = {}

    async def request(**kwargs):
        if version := kwargs["args"].get("extractor_version"):
            store.pages = pages.setdefault(version, {})
        return await FakeStore.request(store, **kwargs)

    monkeypatch.setattr(store, "request", request)
    service = OCR(cache_dir=tmp_path / "cache", dpi=72)
    agent = agent_with_store(service, store, monkeypatch)
    selector = {"blob_id": store.blob_id, "page_no": 1}
    with fitz.open(store.path) as pdf:
        png = ocr_module._render(pdf[0], 72)
    legacy_key = hashlib.sha256(
        f"{hashlib.sha256(png).hexdigest()}\0{service.model}\0{PROMPT_VERSION}\0text".encode(),
    ).hexdigest()
    assert service._cache_key(png, "text", 0) == legacy_key
    assert service._cache_key(png, "text", 90) != legacy_key

    first = await agent._handlers["ocr_page"](selector)
    zero = await agent._handlers["ocr_page"]({**selector, "rotation": 0})
    turned = await agent._handlers["ocr_page"]({**selector, "rotation": 90})
    batch = await agent._handlers["ocr_document"]({"blob_id": store.blob_id, "rotation": 90})
    assert list(pages) == [f"q8_0:{PROMPT_VERSION}", f"q8_0:{PROMPT_VERSION}:rotation=90"]
    assert first["text"] == zero["text"] and zero["cached"]
    assert first["page_size"] == zero["page_size"] == {"width": 200, "height": 150, "unit": "px"}
    assert not turned["cached"]
    assert batch["pages"][0]["cached"]
    assert turned["page_size"] == batch["pages"][0]["page_size"] == {"width": 150, "height": 200, "unit": "px"}
    assert inference == ["text", "text"]

@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["agent", "mcp", "unknown", None])
async def test_private_blob_ocr_gates_cached_text(tmp_path, scan, monkeypatch, inference, origin):
    store = FakeStore(scan())
    store.sensitivity = "private"
    store.version = 7
    store.pages[1] = {"page_no": 1, "text": "Private transcription", "needs_review": False}
    agent = agent_with_store(OCR(cache_dir=tmp_path / "cache"), store, monkeypatch)
    selector = {"document_id": DOCUMENT_ID, "version_id": "v7"}
    with _request_scope({"origin": origin, "trace_id": "trace"}, from_websocket=True) if origin else nullcontext():
        page = await agent._handlers["ocr_page"]({**selector, "page_no": 1})
        document = await agent._handlers["ocr_document"](selector)
    assert page["page_no"] == 1 and page["document_id"] == document["document_id"] == DOCUMENT_ID
    if origin == "agent":
        assert page["text"] == document["pages"][0]["text"] == "Private transcription"
    else:
        assert page["redacted"] == document["redacted"] == "private"
        assert page["text"] is None and document["pages"] is None
        assert page["error"]["code"] == document["error"]["code"] == "forbidden"
        assert [op for op, _ in store.calls] == ["blob_locate", "blob_locate"]
    assert not inference


@pytest.mark.asyncio
@pytest.mark.parametrize(("location", "code"), [
    ({"sensitivity": "public", "path": None}, "forbidden"),
    ({"sensitivity": "public"}, "forbidden"),
    ({"error": {"code": "not_found", "message": "No such blob"}}, "not_found"),
    ({"error": {"code": "forbidden", "message": "Blob is not accessible"}}, "forbidden"),
])
async def test_ocr_returns_location_error_without_transcribing(tmp_path, scan, monkeypatch, inference, location, code):
    store = FakeStore(scan())
    store.location_result = location
    agent = agent_with_store(OCR(cache_dir=tmp_path / "cache"), store, monkeypatch)
    selector = {"blob_id": store.blob_id}
    with _request_scope({"origin": "mcp"}, from_websocket=True):
        page = await agent._handlers["ocr_page"]({**selector, "page_no": 1})
        document = await agent._handlers["ocr_document"](selector)
    assert page["error"]["code"] == document["error"]["code"] == code
    assert "text" not in page and "pages" not in document
    assert not inference


@pytest.mark.asyncio
@pytest.mark.parametrize(("origin", "code"), [("mcp", "forbidden"), ("agent", "forbidden"), ("mcp", "unavailable")])
async def test_ocr_keeps_public_text_only_on_untrusted_write_denial(tmp_path, scan, monkeypatch, inference, origin, code):
    store = FakeStore(scan())
    store.publish_error = code
    agent = agent_with_store(OCR(cache_dir=tmp_path / "cache", dpi=72), store, monkeypatch)
    selector = {"blob_id": store.blob_id}
    with _request_scope({"origin": origin}, from_websocket=True):
        page = await agent._handlers["ocr_page"]({**selector, "page_no": 1})
        document = await agent._handlers["ocr_document"](selector)
    if origin == "mcp" and code == "forbidden":
        assert page["persisted"] is document["persisted"] is False
        assert page["text"] == document["pages"][0]["text"] == "Synthetic archive text"
        assert "version_id" not in page and "section" not in document["pages"][0]
    else:
        assert page["error"] == document["error"] == "Store doc_publish_extraction failed: Store refused extraction"
    assert inference == ["text"]
    assert not store.pages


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
        ("doc_extraction_get", {**args, "extractor": "glm-ocr",
                               "extractor_version": f"q8_0:{PROMPT_VERSION}", "pages": [1]}),
    ]
    assert not inference


@pytest.mark.asyncio
async def test_pinned_blob_uses_verified_bytes_and_publishes_on_pinned_registration(
    tmp_path, scan, monkeypatch, inference,
):
    store = FakeStore(scan())
    service = OCR(cache_dir=tmp_path / "cache", model="registry.test:5000/custom/reader:demo", dpi=72)
    agent = agent_with_store(service, store, monkeypatch)

    async def replace_after_verification(**kwargs):
        if kwargs["operation"] == "doc_extraction_get":
            store.path.write_bytes(b"Replaced after initial SHA-256 check")
        return await store.request(**kwargs)

    monkeypatch.setattr(agent, "request", replace_after_verification)
    result = await agent._handlers["ocr_page"]({
        "blob_id": store.blob_id, "version_id": "source-v4", "page_no": 1, "mode": "table",
    })
    assert result["text"] == "Synthetic archive text"
    assert result["version_id"] == "v1"
    assert inference == ["table"]
    (_, lookup), (_, publish) = store.calls[1:]
    for args in (lookup, publish):
        assert args["document_id"] == DOCUMENT_ID
        assert args["version_id"] == "source-v4"
        assert args["extractor"] == "registry.test:5000/custom/reader"
        assert args["extractor_version"] == f"demo:{PROMPT_VERSION}:table"


@pytest.mark.asyncio
@pytest.mark.parametrize("via_ingest", [False, True])
async def test_stored_ocr_continues_and_publishes_after_a_page_error(
    tmp_path, scan, monkeypatch, inference, via_ingest,
):
    store = FakeStore(scan(3))
    docs = tmp_path / "documents"
    docs.mkdir()
    service = OCR(cache_dir=tmp_path / "cache", allowed_roots=[docs], dpi=72)
    entries = []
    agent = agent_with_store(service, store, monkeypatch, entries)
    render = ocr_module._render_pdf
    fail_render = True

    def fail_middle_page(source, page_no, dpi):
        if fail_render and page_no == 2:
            raise OCRError("Synthetic rendering error")
        return render(source, page_no, dpi)

    monkeypatch.setattr(ocr_module, "_render_pdf", fail_middle_page)
    if via_ingest:
        source = docs / "original.pdf"
        source.write_bytes(store.content)
        job = await agent._handlers["ingest_file_async"]({"path": str(source)})
        await asyncio.gather(*agent._ingest_tasks)
        assert (await agent._handlers["ingest_status"]({"job_id": job["job_id"]}))["phase"] == "done"
        entry, = entries
        assert entry.metadata["version_id"] == "v1"
        assert entry.content.count("Synthetic archive text") == 2
        assert [row["page_no"] for row in entry.metadata["ocr_pages"] if row["needs_review"]] == [2]
    else:
        result = await agent._handlers["ocr_document"]({"blob_id": store.blob_id})
        assert result["needs_review_pages"] == [2]
        assert result["processed_pages"] == 3
        assert result["pages"][1]["section"]["body_hash"] == hashlib.sha256(b"").hexdigest()
    assert list(store.pages) == [1, 2, 3]
    assert store.pages[1]["text"] == store.pages[3]["text"] == "Synthetic archive text"
    failed = store.pages[2]
    assert failed["text"] == "" and failed["needs_review"] and failed["confidence"] is None
    assert failed["review_reason"] == "OCR failed (OCRError): Synthetic rendering error"

    fail_render = False
    retry = await agent._handlers["ocr_document"]({"blob_id": store.blob_id})
    # Synthetic pages are identical images, so page 2 hits the local content
    # cache once it renders; the point is that it is re-published with text.
    assert retry["version_id"] == "v2" and retry["cached_pages"] == 3
    assert store.pages[2]["text"] == "Synthetic archive text" and not store.pages[2]["needs_review"]
    assert not retry["needs_review_pages"]
    assert retry["pages"][1]["text"] == "Synthetic archive text"
    operation, args = store.calls[-1]
    assert operation == "doc_publish_extraction"
    assert [page["page_no"] for page in args["pages"]] == [2]
    assert not store.pages[2]["needs_review"]


@pytest.mark.asyncio
@pytest.mark.parametrize("repeat_first", [False, True])
async def test_store_ocr_backend_unavailable_does_not_publish(tmp_path, scan, monkeypatch, repeat_first):
    store = FakeStore(scan())
    service = OCR(cache_dir=tmp_path / "cache", dpi=72)
    agent = agent_with_store(service, store, monkeypatch)
    options = []

    class Unavailable:
        status = 502

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        def post(self, _url, *, json, **_):
            options.append(json["options"])
            return self

        async def json(self):
            message = (
                "prediction aborted, token repeat limit reached"
                if repeat_first and len(options) == 1 else "Ollama unavailable"
            )
            return {"error": {
                "code": "dispatcher.engine_error", "message": message, "details": {"engine_status": 500},
            }}

    monkeypatch.setattr(ocr_module.aiohttp, "ClientSession", lambda **_: Unavailable())
    result = await agent._handlers["ocr_document"]({"blob_id": store.blob_id})
    assert result["error"] == "OCR backend returned HTTP 502"
    assert [operation for operation, _ in store.calls] == ["blob_locate", "doc_extraction_get"]
    assert options == [{"temperature": 0}] + (
        [{"temperature": 0, "repeat_penalty": 1.1}] if repeat_first else []
    )


@pytest.mark.asyncio
async def test_repeat_limit_twice_publishes_retryable_placeholder(tmp_path, scan, monkeypatch):
    store = FakeStore(scan())
    agent = agent_with_store(OCR(cache_dir=tmp_path / "cache", dpi=72), store, monkeypatch)
    options = []

    class RepeatLimit:
        status = 502

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        def post(self, _url, *, json, **_):
            options.append(json["options"])
            return self

        async def json(self):
            return {"error": {
                "code": "dispatcher.engine_error", "message": "prediction aborted, token repeat limit reached",
                "details": {"engine_status": 500},
            }}

    monkeypatch.setattr(ocr_module.aiohttp, "ClientSession", lambda **_: RepeatLimit())
    result = await agent._handlers["ocr_document"]({"blob_id": store.blob_id})
    assert options == [{"temperature": 0}, {"temperature": 0, "repeat_penalty": 1.1}]
    page, = result["pages"]
    assert page["text"] == "" and page["confidence"] is None and page["needs_review"]
    assert "retry after token repeat limit failed" in page["review_reason"]
    assert store.pages[1]["review_reason"] == page["review_reason"]


@pytest.mark.asyncio
async def test_word_confidence_survives_store_publication_and_lookup(tmp_path, scan, monkeypatch):
    store = FakeStore(scan())
    service = OCR(cache_dir=tmp_path / "cache", dpi=72)
    agent = agent_with_store(service, store, monkeypatch)

    async def generate(*_, options=None):
        return "Jon", [{"token": "Jon", "logprob": math.log(0.5), "top_logprobs": [{"token": "Ron"}]}]

    monkeypatch.setattr(service, "_generate", generate)
    args = {"blob_id": store.blob_id, "page_no": 1}
    report = await agent._handlers["ocr_page"](args)
    expected = [{"text": "Jon", "prob": 0.5, "start": 0, "end": 3, "alternatives": ["Ron"]}]
    assert report["low_confidence_words"] == store.pages[1]["low_confidence_words"] == expected
    assert report["confidence"] == store.pages[1]["confidence"] == 0.5
    assert report["low_word_rate"] == 1.0 and "low_word_rate" not in store.pages[1]

    async def unexpected_inference(*_, options=None):
        pytest.fail("Store confidence lookup should not call the model")

    monkeypatch.setattr(service, "_generate", unexpected_inference)
    cached = await agent._handlers["ocr_page"](args)
    assert cached["cached"] and cached["low_confidence_words"] == expected and cached["confidence"] == 0.5
    assert cached["low_word_rate"] is None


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
    with _request_scope({"origin": "agent"}, from_websocket=True):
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
