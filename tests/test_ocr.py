import asyncio
import base64
import io
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import fitz
import pytest
from PIL import Image, ImageDraw
from pymupdf import mupdf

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


def page_image(*, irregular=False, layout=False, ruling=""):
    canvas = Image.new("L", (600, 560), "white")
    draw = ImageDraw.Draw(canvas)
    if ruling:
        rules = (150, 245, 340, 435) if ruling == "partial" else (25, 200, 365, 530)
        for x in (15, 250, 400, 585):
            draw.line((x, rules[0], x, rules[-1]), fill=0, width=3)
        if ruling != "columns":
            for y in rules:
                draw.line((15, y, 585, y), fill=0, width=3)
    if irregular:
        draw.line([(22, 80), (65, 146), (96, 88), (130, 162), (222, 104)], fill=0, width=9)
    elif layout:
        # Three independently distinguishable tiles: heading, left, right.
        draw.rectangle((138, 30, 426, 56), fill=0)
        for y in range(133, 330, 27):
            draw.rectangle((34, y, 219, y + 10), fill=0)
            draw.rectangle((332, y, 550, y + 10), fill=0)
    elif ruling:
        baselines = (48, 170, 265, 360, 437) if ruling == "partial" else (62, 231, 401)
        for y in baselines:
            for x in (38, 51, 61, 77, 86, 110, 281, 292, 306, 459, 475, 490, 499):
                draw.rectangle((x, y, x + 6, y + 11), fill=0)
    else:
        # Three lines at one pitch, with small, regular line spacing.
        for y in (75, 90, 105):
            for x in range(58, 180, 11):
                draw.rectangle((x, y, x + 6, y + 11), fill=0)
    if ruling == "skewed":
        canvas = canvas.rotate(1, resample=Image.Resampling.BILINEAR, fillcolor="white")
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
async def test_empty_tile_does_not_discard_other_transcribed_tiles(tmp_path, backend):
    service = OCR(cache_dir=tmp_path / "cache")
    data = base64.b64encode(page_image(layout=True)).decode()
    backend.answer = lambda image: "County Register" if image.height < 100 else (
        "" if image.width < 220 else "Right column entry"
    )
    result = await service.ocr_page(image_base64=data)
    assert not result["cached"]
    assert result["text"] == "County Register\n\nRight column entry"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["text", "table"])
async def test_table_rules_do_not_masquerade_as_handwriting(tmp_path, backend, mode):
    service = OCR(cache_dir=tmp_path / "cache")
    printed = await service.ocr_page(
        image_base64=base64.b64encode(page_image(ruling="full")).decode(), mode=mode,
    )
    handwritten = await service.ocr_page(
        image_base64=base64.b64encode(page_image(ruling="full", irregular=True)).decode(), mode=mode,
    )
    assert printed["script_hint"] == "printed" and not printed["needs_review"]
    assert handwritten["script_hint"] == "handwritten" and handwritten["needs_review"]


def _encoded(draw_marks) -> str:
    canvas = Image.new("L", (600, 560), "white")
    draw_marks(ImageDraw.Draw(canvas))
    buf = io.BytesIO()
    canvas.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _draw_proportional_lines(draw, x, tops, *, height=14, scale=1):
    glyph_starts = (0, 7, 18, 26, 38, 48, 55, 67, 76, 84, 96, 105, 112, 123, 131, 143, 153, 160, 172)
    for i, y in enumerate(tops):
        shift = i % 3 * 3
        for relative in glyph_starts:
            left = x + relative * scale + shift
            draw.rectangle((left, y, left + 6 * scale - 1, y + height - 1), fill=0)


@pytest.mark.asyncio
async def test_offset_printed_columns_do_not_merge_baselines(tmp_path, backend):
    def draw_columns(draw):
        _draw_proportional_lines(draw, 30, range(50, 300, 24))
        _draw_proportional_lines(draw, 340, range(62, 312, 24))

    service = OCR(cache_dir=tmp_path / "cache")
    # Table mode keeps the OCR crop in one region; only the classifier
    # should split its mask into columns.
    result = await service.ocr_page(image_base64=_encoded(draw_columns), mode="table")
    assert result["script_hint"] == "printed" and not result["needs_review"]


@pytest.mark.asyncio
async def test_stacked_printed_blocks_can_have_different_line_heights(tmp_path, backend):
    def draw_programme(draw):
        _draw_proportional_lines(draw, 50, [24], height=32, scale=2)
        _draw_proportional_lines(draw, 50, [105, 123, 141, 159], height=11)
        _draw_proportional_lines(draw, 95, [245, 277, 309, 341], height=23, scale=2)

    service = OCR(cache_dir=tmp_path / "cache")
    result = await service.ocr_page(image_base64=_encoded(draw_programme), mode="table")
    assert result["script_hint"] == "printed" and not result["needs_review"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("printed_lines", "expected"), [(4, "handwritten"), (17, "printed")])
async def test_mixed_columns_vote_by_ink_area(tmp_path, backend, printed_lines, expected):
    def draw_mixed(draw):
        _draw_proportional_lines(draw, 30, (38 + i * 24 for i in range(printed_lines)))
        for y, height in [(52, 22), (128, 76), (240, 24), (310, 78)]:
            draw.line([(325, y + height // 2), (368, y), (405, y + height),
                       (443, y + 5), (486, y + height - 5), (570, y + height // 2)],
                      fill=0, width=13)

    service = OCR(cache_dir=tmp_path / "cache")
    result = await service.ocr_page(image_base64=_encoded(draw_mixed), mode="table")
    assert result["script_hint"] == expected
    assert result["needs_review"] is (expected == "handwritten")


@pytest.mark.asyncio
async def test_short_printed_page_is_indeterminate_not_handwritten(tmp_path, backend):
    service = OCR(cache_dir=tmp_path / "cache")

    def one_proportional_line(draw):
        for x in (40, 52, 61, 74, 82, 97, 106, 119, 127, 140, 152, 161):
            draw.rectangle((x, 100, x + 6, 111), fill=0)

    def one_cursive_word(draw):
        draw.line([(40, 108), (80, 100), (120, 112), (160, 101), (200, 110)], fill=0, width=3)

    short = await service.ocr_page(image_base64=_encoded(one_proportional_line))
    assert short["script_hint"] == "indeterminate" and short["needs_review"]
    assert "Too little text" in short["review_reason"]
    cursive = await service.ocr_page(image_base64=_encoded(one_cursive_word))
    assert cursive["script_hint"] == "handwritten" and cursive["needs_review"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ruling", ["skewed", "partial", "columns"])
async def test_non_full_axis_aligned_rules_do_not_hide_printed_text(tmp_path, backend, ruling):
    service = OCR(cache_dir=tmp_path / "cache")
    result = await service.ocr_page(
        image_base64=base64.b64encode(page_image(ruling=ruling)).decode(), mode="table",
    )
    assert result["script_hint"] == "printed" and not result["needs_review"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ruled_blank", [False, True])
async def test_document_records_and_caches_textless_middle_page(tmp_path, backend, ruled_blank):
    pdf = tmp_path / "three_pages.pdf"
    image = page_image()
    with fitz.open() as doc:
        first = doc.new_page(width=400, height=400)
        first.insert_image(first.rect, stream=image)
        middle = doc.new_page(width=400, height=400)
        if ruled_blank:
            for x in (20, 140, 260, 380):
                middle.draw_line((x, 50), (x, 350), width=1.5)
            for y in (50, 150, 250, 350):
                middle.draw_line((20, y), (380, y), width=1.5)
        last = doc.new_page(width=400, height=400)
        last.insert_image(fitz.Rect(10, 10, 390, 390), stream=image)
        doc.save(pdf)

    backend.answer = lambda tile: "" if tile.height > 200 else "Recognized original text"
    service = OCR(cache_dir=tmp_path / "cache", allowed_roots=[tmp_path])
    summary = await service.ocr_document(path=pdf)
    records = [json.loads(line) for line in Path(summary["sidecar_path"]).read_text().splitlines()]
    assert [row["page_no"] for row in records] == [1, 2, 3]
    assert [row["text"] for row in records] == ["Recognized original text", "", "Recognized original text"]
    assert summary["needs_review_pages"] == [2]
    assert records[1]["needs_review"] and "No text recognized" in records[1]["review_reason"]
    assert len(backend.calls) == 2 + ruled_blank

    page = await service.ocr_page(path=pdf, page_no=2)
    assert page["cached"] and {k: v for k, v in page.items() if k != "cached"} == records[1]
    repeated = await service.ocr_document(path=pdf)
    assert repeated["cached_pages"] == 3 and repeated["sidecar_path"] == summary["sidecar_path"]
    assert len(backend.calls) == 2 + ruled_blank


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
async def test_document_pages_a_long_pdf_and_reuses_page_cache(tmp_path, backend):
    pdf = tmp_path / "long.pdf"
    image = page_image()
    with fitz.open() as doc:
        # Identical pages deliberately give the first two chunks the same
        # ordered image keys; the chunks must still store different page numbers.
        xref = 0
        for _ in range(45):
            page = doc.new_page(width=300, height=280)
            if xref:
                page.insert_image(page.rect, xref=xref)
            else:
                xref = page.insert_image(page.rect, stream=image)
        doc.save(pdf)

    service = OCR(cache_dir=tmp_path / "cache", allowed_roots=[tmp_path], max_pages=20, dpi=72)
    handle = make_agent(service)._handlers["ocr_document"]
    args = {"path": str(pdf)}
    sidecars = []
    for start, end, next_page, cached in ((1, 20, 21, 19), (21, 40, 41, 20), (41, 45, None, 5)):
        summary = await handle(args)
        assert (summary["start_page"], summary["end_page"], summary["next_start_page"]) == (
            start, end, next_page,
        )
        assert summary["truncated"] is (next_page is not None)
        assert summary["total_pages"] == 45 and summary["processed_pages"] == end - start + 1
        assert summary["cached_pages"] == cached
        sidecar = Path(summary["sidecar_path"])
        records = [json.loads(line) for line in sidecar.read_text().splitlines()]
        assert [row["page_no"] for row in records] == list(range(start, end + 1))
        assert all(row["text"] == "Recognized original text" for row in records)
        sidecars.append(sidecar)
        args = {**args, "start_page": summary["next_start_page"]}

    assert len(set(sidecars)) == 3
    repeated = await handle({"path": str(pdf), "start_page": 21})
    assert repeated["cached_pages"] == 20 and Path(repeated["sidecar_path"]) == sidecars[1]
    for start in (0, -1, 46, True, "2"):
        error = await handle({"path": str(pdf), "start_page": start})
        assert error["error"].startswith("start_page")
    assert len(backend.calls) == 1


@pytest.mark.asyncio
async def test_document_pages_naturally_sorted_images(tmp_path, backend):
    images = tmp_path / "images"
    images.mkdir()
    regular = page_image()
    (images / "page10.png").write_bytes(regular)
    (images / "page2.png").write_bytes(page_image(irregular=True))
    (images / "page1.png").write_bytes(regular)
    service = OCR(cache_dir=tmp_path / "cache", allowed_roots=[tmp_path], max_pages=2)

    first = await service.ocr_document(path=images)
    assert first["needs_review_pages"] == [2]
    assert first["next_start_page"] == 3 and first["truncated"]
    last = await service.ocr_document(path=images, start_page=first["next_start_page"])
    assert last["start_page"] == last["end_page"] == 3
    assert last["next_start_page"] is None and not last["truncated"]
    assert last["cached_pages"] == 1 and last["needs_review_pages"] == []
    row = json.loads(Path(last["sidecar_path"]).read_text())
    assert row["page_no"] == 3 and row["script_hint"] == "typed"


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
    page, = result.metadata["ocr_pages"]
    assert page["source"] == "ocr" and page["page_no"] == 1
    assert len(backend.calls) == 1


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
async def test_native_render_exception_surfaces_on_skills_and_falls_back_for_ingest(
    tmp_path, backend, monkeypatch, caplog,
):
    class NativeRenderError(Exception):
        """Stand-in for the native exception, not a RuntimeError subclass."""

    def broken_pixmap(*args, **kwargs):
        raise NativeRenderError("internal backend detail")

    pdf = tmp_path / "broken-render.pdf"
    write_pdf(pdf)
    monkeypatch.setattr(mupdf, "FzErrorBase", NativeRenderError)
    monkeypatch.setattr(fitz.Page, "get_pixmap", broken_pixmap)
    service = OCR(cache_dir=tmp_path / "cache", allowed_roots=[tmp_path])
    agent = make_agent(service)
    page = await agent._handlers["ocr_page"]({"path": str(pdf), "page_no": 1})
    document = await agent._handlers["ocr_document"]({"path": str(pdf)})
    assert page == document == {"error": "Could not render PDF page 1 (NativeRenderError)"}
    result = await fetch_file(str(pdf), ocr=service)
    assert result.content.strip() == "17"
    assert "OCR failed for PDF page 1" in caplog.text
    assert not backend.calls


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
