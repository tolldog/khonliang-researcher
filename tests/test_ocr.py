import asyncio
import base64
import io
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import fitz
import pytest
from PIL import Image, ImageDraw

from researcher.agent import _extend_with_native_handlers
from researcher.fetcher import fetch_file, fetch_url, FetchNoContentError
from researcher.ocr import OCR


class Reply:
    def __init__(self, data, status=200):
        self.data = data
        self.status = status
        self.headers = {"Content-Type": "application/pdf"}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def json(self):
        return self.data

    async def read(self):
        return self.data

    def raise_for_status(self):
        assert self.status == 200


class FakeOllama:
    def __init__(self, monkeypatch):
        self.calls = []
        self.answer = lambda _: "Recognized original text"
        self.pdf = None
        self.status = 200
        monkeypatch.setattr("researcher.ocr.aiohttp.ClientSession", self.session)

    def session(self, **_):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    def post(self, url, *, json, allow_redirects):
        assert url == "http://127.0.0.1:11435/api/generate"
        assert not allow_redirects
        assert json["stream"] is False and json["options"]["temperature"] == 0
        assert len(json["images"]) == 1
        data = base64.b64decode(json["images"][0], validate=True)
        with Image.open(io.BytesIO(data)) as image:
            self.calls.append((json["model"], json["prompt"], image.size))
            return Reply({"response": self.answer(image)}, status=self.status)

    def get(self, url, **_):
        assert url == "https://example.test/scan.pdf"
        assert self.pdf is not None
        return Reply(self.pdf)


@pytest.fixture
def backend(monkeypatch):
    return FakeOllama(monkeypatch)


def page_image(*, irregular=False, layout=False):
    canvas = Image.new("L", (600, 560), "white")
    draw = ImageDraw.Draw(canvas)
    if irregular:
        draw.line([(22, 80), (65, 146), (96, 88), (130, 162), (222, 104)], fill=0, width=9)
    elif layout:
        # Three independently distinguishable tiles: heading, left, right.
        draw.rectangle((138, 30, 426, 56), fill=0)
        for y in range(133, 330, 27):
            draw.rectangle((34, y, 219, y + 10), fill=0)
            draw.rectangle((332, y, 550, y + 10), fill=0)
    else:
        for y in (75, 95, 115):
            for x in range(58, 180, 11):
                draw.rectangle((x, y, x + 6, y + 11), fill=0)
    buf = io.BytesIO()
    canvas.save(buf, "PNG")
    return buf.getvalue()


def write_pdf(path, *, irregular=False, native_text=""):
    with fitz.open() as doc:
        if native_text:
            doc.new_page().insert_text((60, 90), native_text)
        page = doc.new_page(width=400, height=400)
        page.insert_image(page.rect, stream=page_image(irregular=irregular))
        page.insert_text((40, 395), "17")  # a negligible text layer (page number)
        doc.save(path)


def make_agent(ocr, stored=None):
    async def publish(self, *_):
        pass

    agent = SimpleNamespace(register_skills=lambda: [], _handlers={})
    agent.publish = MethodType(publish, agent)
    knowledge = SimpleNamespace(add=(stored if stored is not None else []).append)
    pipeline = SimpleNamespace(config={}, ocr=ocr, knowledge=knowledge)
    _extend_with_native_handlers(agent, pipeline)
    return agent


@pytest.mark.asyncio
async def test_page_skill_preserves_heading_and_column_order(tmp_path, backend):
    service = OCR(cache_dir=tmp_path / "cache")
    agent = make_agent(service)
    backend.answer = lambda image: ("County Register" if image.height < 100 else
                                    "Left column entry" if image.width < 220 else "Right column entry")
    result = await agent._handlers["ocr_page"]({"image_base64": base64.b64encode(page_image(layout=True)).decode()})
    assert result["text"] == "County Register\n\nLeft column entry\n\nRight column entry"
    assert result["tag"] == "q8_0"
    assert result["page_size"] == {"width": 600, "height": 560, "unit": "px"}
    assert {"ocr_page", "ocr_document"} <= {skill.name for skill in agent.register_skills()}
    assert {mode for _, mode, _ in backend.calls} == {"Text Recognition:"}


@pytest.mark.asyncio
async def test_document_natural_order_page_cap_and_content_cache(tmp_path, backend):
    folder = tmp_path / "images"
    folder.mkdir()
    data = page_image()
    (folder / "page10.png").write_bytes(data)
    (folder / "page2.png").write_bytes(page_image(irregular=True))
    service = OCR(cache_dir=tmp_path / "cache", allowed_roots=[tmp_path], max_pages=1)
    agent = make_agent(service)
    args = {"path": str(folder), "mode": "table"}
    first = await agent._handlers["ocr_document"](args)
    assert first["truncated"] and first["total_pages"] == 2
    assert first["processed_pages"] == 1 and first["needs_review_pages"] == [1]
    sidecar = Path(first["sidecar_path"])
    record = json.loads(sidecar.read_text())
    assert record["page_no"] == 1 and record["script_hint"] == "handwritten"
    assert record["text"] == "Recognized original text" and record["created_at"]
    calls = len(backend.calls)
    again = await agent._handlers["ocr_document"](args)
    assert again["sidecar_path"] == first["sidecar_path"] and again["cached_pages"] == 1
    assert len(backend.calls) == calls
    assert {prompt for _, prompt, _ in backend.calls} == {"Table Recognition:"}

    (folder / "page2.png").write_bytes(data)
    replaced = await agent._handlers["ocr_document"](args)
    assert replaced["cached_pages"] == 0 and replaced["sidecar_path"] != first["sidecar_path"]
    assert replaced["needs_review_pages"] == []
    formula = await agent._handlers["ocr_document"]({**args, "mode": "formula"})
    assert formula["cached_pages"] == 0
    assert backend.calls[-1][1] == "Formula Recognition:"


@pytest.mark.asyncio
async def test_concurrent_identical_pages_share_one_inference(tmp_path, backend):
    service = OCR(cache_dir=tmp_path / "cache")
    image = base64.b64encode(page_image()).decode()
    first, second = await asyncio.gather(*(service.ocr_page(image_base64=image) for _ in range(2)))
    assert first["text"] == second["text"] == "Recognized original text"
    assert first["cached"] != second["cached"]
    assert len(backend.calls) == 1


def test_malformed_string_roots_do_not_allow_the_filesystem():
    with pytest.raises(ValueError, match="list of absolute directories"):
        OCR.from_config({"ocr": {"enabled": True, "allowed_roots": "/only/this/directory"}})


@pytest.mark.asyncio
async def test_path_skills_reject_traversal_and_escaping_symlinks(tmp_path, backend):
    root = tmp_path / "allowed"
    root.mkdir()
    external = tmp_path / "private.png"
    external.write_bytes(page_image())
    inside = root / "inside.png"
    inside.write_bytes(page_image())
    alias = root / "alias.png"
    alias.symlink_to(external)
    service = OCR(cache_dir=tmp_path / "cache", allowed_roots=[root])
    for path in (external, alias, root / ".." / "allowed" / "inside.png"):
        with pytest.raises(PermissionError):
            await service.ocr_page(path=path)
    # A directory must validate each selected image, not just the directory.
    with pytest.raises(PermissionError):
        await service.ocr_document(path=root)
    assert not backend.calls


@pytest.mark.asyncio
async def test_pdf_ingest_prefers_native_text_and_persists_review_note(tmp_path, backend):
    pdf = tmp_path / "notes.pdf"
    native = "Native text at the start of the document must stay intact."
    write_pdf(pdf, irregular=True, native_text=native)
    service = OCR(cache_dir=tmp_path / "cache", allowed_roots=[tmp_path])
    stored = []
    agent = make_agent(service, stored)
    job = await agent._handlers["ingest_file_async"]({"path": str(pdf)})
    await asyncio.gather(*agent._ingest_tasks)
    status = await agent._handlers["ingest_status"]({"job_id": job["job_id"]})
    assert status["phase"] == "done", status
    entry, = stored
    assert entry.content.index(native) < entry.content.index("Recognized original text")
    assert "needs human review" in entry.content
    page, = entry.metadata["ocr_pages"]
    assert page["page_no"] == 2 and page["source"] == "ocr"
    assert page["script_hint"] == "handwritten" and page["needs_review"] and page["review_reason"]
    skill_page = await agent._handlers["ocr_page"]({"path": str(pdf), "page_no": 2})
    assert skill_page["cached"] and skill_page["page_no"] == 2
    assert skill_page["page_size"]["width"] == 834  # 400 pt rendered at 150 dpi
    assert len(backend.calls) == 1


@pytest.mark.asyncio
async def test_web_scanned_pdf_uses_ocr_before_no_content_rejection(tmp_path, backend):
    with fitz.open() as doc:
        page = doc.new_page(width=400, height=400)
        page.insert_image(page.rect, stream=page_image())
        backend.pdf = doc.tobytes()
    url = "https://example.test/scan.pdf"
    with pytest.raises(FetchNoContentError):
        await fetch_url(url)
    service = OCR(cache_dir=tmp_path / "cache")
    result = await fetch_url(url, ocr=service)
    assert result.content == "Recognized original text"
    assert result.metadata["ocr_pages"][0]["script_hint"] == "typed"


@pytest.mark.asyncio
async def test_existing_pdf_fallback_logs_and_keeps_sparse_native_text(tmp_path, backend, caplog):
    pdf = tmp_path / "scan.pdf"
    write_pdf(pdf)
    ordinary = await fetch_file(str(pdf))
    assert ordinary.content.strip() == "17"
    assert not backend.calls and "OCR disabled" in caplog.text
    service = OCR(cache_dir=tmp_path / "cache", allowed_roots=[tmp_path])
    backend.status = 503
    fallback = await fetch_file(str(pdf), ocr=service)
    assert fallback.content == ordinary.content
    assert len(backend.calls) == 1 and "OCR failed for PDF page 1" in caplog.text
    assert "ocr_pages" not in fallback.metadata
    backend.status = 200
    recovered = await fetch_file(str(pdf), ocr=service)
    assert "Recognized original text" in recovered.content  # failed requests weren't cached


@pytest.mark.asyncio
async def test_local_image_ingest_and_outside_pdf_fallback(tmp_path, backend):
    root = tmp_path / "root"
    root.mkdir()
    image = root / "page.png"
    image.write_bytes(page_image())
    pdf = tmp_path / "outside.pdf"
    write_pdf(pdf)
    service = OCR(cache_dir=tmp_path / "cache", allowed_roots=[root])
    assert (await fetch_file(str(pdf), ocr=service)).content.strip() == "17"
    assert not backend.calls
    result = await fetch_file(str(image), ocr=service)
    assert result.format.value == "image" and result.content == "Recognized original text"
    assert result.metadata["ocr_pages"][0]["page_no"] == 1
