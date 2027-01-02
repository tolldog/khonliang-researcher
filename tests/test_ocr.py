import asyncio
import base64
import io
import json
import math
from collections import deque
from pathlib import Path
from random import Random
from types import MethodType, SimpleNamespace

import fitz
import pytest
from PIL import Image, ImageDraw
from pymupdf import mupdf

from researcher.agent import _extend_with_native_handlers
from researcher.fetcher import fetch_file, fetch_url, FetchNoContentError
from researcher.ocr import OCR, OCRError, _OCRBackendUnavailable, _Tile, _tiles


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


class FakeDispatcher:
    def __init__(self, monkeypatch):
        self.calls = []
        self.answer = lambda _: "Recognized original text"
        self.pdf = None
        self.status = 200
        self.locality = "gpu_local"
        self.expected_localities = ["gpu_local", "cpu_local", "gpu_remote"]
        self.replies = deque()
        self.options = []
        monkeypatch.setattr("researcher.ocr.aiohttp.ClientSession", self.session)

    def session(self, **_):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    def post(self, url, *, json, allow_redirects):
        assert url == "http://127.0.0.1:8790/v1/submit"
        assert not allow_redirects
        assert json["mode"] == "sync" and json["options"]["temperature"] == 0
        assert json["requirements"] == {"locality_acceptable": self.expected_localities}
        assert json["logprobs"] is True and json["top_logprobs"] == 6
        message, = json["messages"]
        assert message["role"] == "user"
        encoded, = message["images"]
        self.options.append(json["options"])
        data = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(data)) as image:
            self.calls.append((json["model"], message["content"], image.size))
            if self.replies:
                reply = self.replies.popleft()
            else:
                answer = self.answer(image)
                reply = Reply({"text": answer} if isinstance(answer, str) else answer, status=self.status)
            if reply.status != 200:
                return reply
            return Reply({"locality": self.locality, "result": reply.data})

    def get(self, url, **_):
        assert url == "https://example.test/scan.pdf"
        assert self.pdf is not None
        return Reply(self.pdf)


@pytest.fixture
def backend(monkeypatch):
    return FakeDispatcher(monkeypatch)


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


def _pencil_line(draw, x, y, shade):
    for stroke in (
        ((0, 10), (4, 1), (8, 12)),
        ((14, 8), (19, 3), (24, 11)),
        ((31, 13), (38, 0), (43, 9)),
    ):
        draw.line([(x + dx, y + dy) for dx, dy in stroke], fill=shade, width=4)


def margin_page(*, side, ruled, pencil):
    # Slight paper texture and JPEG encoding, with body and notes made of
    # distinct pixel tones so the fake backend can check what each crop sees.
    canvas = Image.frombytes(
        "L", (600, 560), bytes(222 + (x % 17 + y % 13) // 2 for y in range(560) for x in range(600)),
    )
    draw = ImageDraw.Draw(canvas)
    on_left = side == "left"
    body_x, note_x = (150, 25) if on_left else (45, 524)
    if ruled:
        draw.line((120, 25, 120, 530), fill=70, width=3)
    for y in range(85, 391, 20):
        for x in range(body_x, body_x + 360, 11):
            draw.rectangle((x, y, x + 6, y + 10), fill=20)
    if pencil is not None:
        # Two handwritten-style notes, each beside a different body line.
        _pencil_line(draw, note_x, 101, pencil)
        _pencil_line(draw, note_x, 241, pencil)
    buf = io.BytesIO()
    canvas.save(buf, "JPEG", quality=96)
    return base64.b64encode(buf.getvalue()).decode()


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
    pipeline = SimpleNamespace(config={}, ocr=ocr, knowledge=knowledge, sync_passages=lambda entry: None)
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
@pytest.mark.parametrize(("side", "ruled", "pencil"), [
    ("left", True, 155),
    ("left", True, 190),
    ("right", False, 188),
])
async def test_ocr_transcribes_sparse_marginalia_after_the_body(tmp_path, backend, side, ruled, pencil):
    def transcribe(tile):
        darkest, _ = tile.getextrema()
        if tile.width > 300:
            assert darkest < 40
            return "This deed conveys the property."
        assert tile.width < 85
        assert abs(darkest - pencil) <= 10
        _, rows = tile.point(lambda px: 255 if px <= pencil + 10 else 0).getprojection()
        assert any(rows[:35]) and any(rows[-35:])
        assert not any(rows[35:-35])
        return "$35\nNo. 496"

    backend.answer = transcribe
    service = OCR(cache_dir=tmp_path / "cache")
    result = await service.ocr_page(image_base64=margin_page(side=side, ruled=ruled, pencil=pencil))
    assert result["text"] == "This deed conveys the property.\n\n### Margin notes\n\n$35\nNo. 496"


@pytest.mark.asyncio
@pytest.mark.parametrize("mirror", [False, True])
async def test_ocr_finds_close_margin_notes_without_a_page_height_gap(tmp_path, backend, mirror):
    canvas = Image.new("L", (600, 560), color=228)
    draw = ImageDraw.Draw(canvas)
    # The short notes are ~2% of the page width from the aligned body edge,
    # on just the first two lines. Broken ruling farther down crosses the
    # gap's x range but neither touches the notes nor forms a removable rule.
    for y in range(62, 380, 20):
        for x in range(92, 452, 11):
            draw.rectangle((x, y, x + 6, y + 10), fill=20)
    for y in (143, 231, 347):
        draw.line((84, y, 84, y + 12), fill=190)
    _pencil_line(draw, 35, 60, 105)
    _pencil_line(draw, 35, 80, 105)
    if mirror:
        canvas = canvas.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    buf = io.BytesIO()
    canvas.save(buf, "JPEG", quality=96)

    def transcribe(tile):
        darkest, _ = tile.getextrema()
        if tile.width > 300:
            assert darkest < 40
            return "This deed conveys the property."
        assert tile.width < 85
        assert 95 <= darkest <= 115
        _, rows = tile.point(lambda px: 255 if px < 125 else 0).getprojection()
        assert any(rows[10:24]) and any(rows[-24:-10])
        return {
            "text": "No. 496\n$35",
            "logprobs": [_token("No. ", 0.999), _token("496", 0.52), _token("\n$35", 0.999)],
        }

    backend.answer = transcribe
    service = OCR(cache_dir=tmp_path / "cache")
    result = await service.ocr_page(image_base64=base64.b64encode(buf.getvalue()).decode())
    assert result["text"] == "This deed conveys the property.\n\n### Margin notes\n\nNo. 496\n$35"
    assert result["needs_review"]
    assert [word["text"] for word in result["low_confidence_words"]] == ["496"]
    word, = result["low_confidence_words"]
    assert result["text"][word["start"]:word["end"]] == "496"


@pytest.mark.asyncio
async def test_ocr_finds_notes_four_pixels_from_body_on_edged_scan(tmp_path, backend):
    canvas = Image.new("L", (760, 1200), color=226)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 759, 15), fill=60)
    draw.rectangle((0, 0, 2, 1199), fill=60)
    draw.rectangle((752, 0, 759, 1199), fill=60)
    # A shadow just inside the edge joins both annotations in the global
    # adaptive y projection but is separate from either in a local window.
    draw.rectangle((3, 130, 5, 185), fill=195)
    for i, y in enumerate(range(48, 1200, 212)):
        shade = 195 if i % 2 else 172
        draw.rectangle((18, y, 21, min(y + 20, 1199)), fill=shade)
    for i, y in enumerate(range(132, 1060, 34)):
        draw.line((0, y - 7, 743, y - 7), fill=110, width=4)
        for x in range(118, (696, 709, 723, 737)[i % 4], 13):
            draw.rectangle((x, y, x + 7, y + 12), fill=20)
    # The longest pen line reaches x=113, only a few pixels before the
    # aligned body at x=118. Both notes sit next to the first two body lines.
    for points in (
        [(44, 145), (47, 131), (54, 144), (58, 131)],
        [(66, 142), (75, 131), (80, 145), (84, 135)],
        [(93, 142), (103, 131), (112, 143)],
        [(44, 179), (47, 165), (54, 179), (58, 165)],
        [(63, 176), (71, 167), (74, 180), (78, 171)],
        [(84, 180), (91, 165), (97, 178)],
    ):
        draw.line(points, fill=73, width=3)
    buf = io.BytesIO()
    canvas.save(buf, "JPEG", quality=96)

    def transcribe(tile):
        darkest, _ = tile.getextrema()
        if tile.width > 300:
            assert 630 <= tile.width <= 645  # Keep the ragged type, not the borders.
            assert darkest < 40
            return "This deed conveys the property."
        assert 78 <= tile.width <= 96
        assert 63 <= darkest <= 83
        _, rows = tile.point(lambda px: 255 if px < 100 else 0).getprojection()
        assert any(rows[:27]) and any(rows[-27:])
        middle = len(rows) // 2
        assert not any(rows[middle - 3:middle + 3])
        return "No. 496\n$35"

    backend.answer = transcribe
    service = OCR(cache_dir=tmp_path / "cache")
    result = await service.ocr_page(image_base64=base64.b64encode(buf.getvalue()).decode())
    assert result["text"] == "This deed conveys the property.\n\n### Margin notes\n\nNo. 496\n$35"


def test_single_tile_preserves_isolated_inscription_with_side_ink():
    data = base64.b64decode(margin_page(side="left", ruled=True, pencil=155))
    (tile,), _, _ = _tiles(data, "text", single_tile=True)
    assert not tile.margin
    with Image.open(io.BytesIO(base64.b64decode(tile.encoded))) as crop:
        assert crop.size == (600, 560)
        assert crop.crop((25, 100, 72, 117)).getextrema()[0] < 170
        assert crop.crop((150, 85, 500, 100)).getextrema()[0] < 40


@pytest.mark.asyncio
async def test_margin_rule_and_paper_texture_do_not_make_a_note_tile(tmp_path, backend):
    service = OCR(cache_dir=tmp_path / "cache")
    result = await service.ocr_page(image_base64=margin_page(side="left", ruled=True, pencil=None))
    assert result["text"] == "Recognized original text"
    assert len(backend.calls) == 1


@pytest.mark.asyncio
async def test_empty_tile_does_not_discard_other_transcribed_tiles(tmp_path, backend):
    service = OCR(cache_dir=tmp_path / "cache")
    data = base64.b64encode(page_image(layout=True)).decode()
    backend.answer = lambda image: "County Register" if image.height < 100 else (
        "```markdown\n\n```" if image.width < 220 else "Right column entry"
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
    assert len(backend.calls) == 2  # One intact table tile per image, even in text mode.


@pytest.mark.asyncio
@pytest.mark.parametrize("numbered", [True, False])
async def test_body_keeps_list_labels_without_mistaking_marks_for_notes(tmp_path, backend, numbered):
    def draw_page(draw):
        for line, y in enumerate(range(70, 381, 20)):
            for x in range(110, 470, 11):
                draw.rectangle((x, y, x + 6, y + 10), fill=20)
            if numbered and line % 2 == 0:
                # Compact, three-glyph outdented paragraph numbers.
                for x in (26, 34, 42):
                    draw.rectangle((x, y + 4, x + 4, y + 10), fill=20)
        if not numbered:
            draw.ellipse((24, 94, 43, 113), fill=25)
            draw.ellipse((24, 225, 43, 244), fill=25)
            draw.polygon([(21, 320), (48, 317), (61, 332), (47, 337), (23, 334)], fill=130)
            draw.line((24, 275, 50, 283), fill=40, width=3)

    def transcribe(tile):
        assert tile.width > 400  # The body crop still includes the numbered prefix.
        if numbered:
            prefix = tile.crop((10, 10, 35, 22))
            assert prefix.getextrema()[0] < 40
        return "1. First paragraph\n2. Second paragraph" if numbered else "Body without notes"

    backend.answer = transcribe
    service = OCR(cache_dir=tmp_path / "cache")
    result = await service.ocr_page(image_base64=_encoded(draw_page))
    assert result["text"] == ("1. First paragraph\n2. Second paragraph" if numbered else "Body without notes")


@pytest.mark.asyncio
@pytest.mark.parametrize(("count", "close", "indented"), [
    (8, False, False),
    (2, True, False),
    (2, True, True),
])
async def test_ocr_keeps_right_aligned_labels_of_multiline_paragraphs(tmp_path, backend, count, close, indented):
    canvas = Image.new("L", (600, 1000), color=228)
    draw = ImageDraw.Draw(canvas)
    label_right = 112 if close else 87
    glyphs = [(4, 4, 3), (4, 4, 3, 4, 4), (5, 3, 5, 3), (6, 4, 4), (3, 4, 4, 3),
              (3, 5, 4, 5, 4), (3, 4, 5), (4, 4, 3, 4)]
    paragraph_tops = []
    leftmost = label_right
    for paragraph, widths in enumerate(glyphs[:count]):
        start = 65 + paragraph * (90 if indented else 118)
        paragraph_tops.append(start)
        for line in range(5):
            y = start + line * 18
            x0 = 134 if indented and paragraph and not line else 120
            for x in range(x0, x0 + 360, 12):
                draw.rectangle((x, y, x + 7, y + 11), fill=20)
        x = label_right
        for width in reversed(widths):
            leftmost = min(leftmost, x - width + 1)
            draw.rectangle((x - width + 1, start + 1, x, start + 11), fill=20)
            x -= width + 3
    buf = io.BytesIO()
    canvas.save(buf, "PNG")

    def transcribe(tile):
        for start in paragraph_tops:
            top = start - paragraph_tops[0] + 10
            labels = tile.crop((10, top, 10 + label_right - leftmost + 1, top + 12))
            assert labels.getextrema()[0] < 40
        return "Numbered paragraphs with continuation lines."

    backend.answer = transcribe
    service = OCR(cache_dir=tmp_path / "cache")
    result = await service.ocr_page(image_base64=base64.b64encode(buf.getvalue()).decode())
    assert result["text"] == "Numbered paragraphs with continuation lines."
    assert len(backend.calls) == 1


def _encoded(draw_marks) -> str:
    canvas = Image.new("L", (600, 560), "white")
    draw_marks(ImageDraw.Draw(canvas))
    buf = io.BytesIO()
    canvas.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.mark.asyncio
async def test_short_printed_page_is_indeterminate_not_handwritten(tmp_path, backend):
    service = OCR(cache_dir=tmp_path / "cache")

    def one_proportional_line(draw):
        for x in (40, 52, 61, 74, 82, 97, 106, 119, 127, 140, 152, 161):
            draw.rectangle((x, 100, x + 6, 111), fill=0)

    def one_cursive_word(draw):
        draw.line([(40, 108), (80, 100), (120, 112), (160, 101), (200, 110)], fill=0, width=3)

    short = await service.ocr_page(image_base64=_encoded(one_proportional_line))
    assert short["script_hint"] == "indeterminate" and not short["needs_review"]
    assert short["confidence"] is None and short["low_confidence_words"] == []
    cursive = await service.ocr_page(image_base64=_encoded(one_cursive_word))
    assert cursive["script_hint"] == "handwritten" and cursive["needs_review"]
    assert cursive["confidence"] is None and "no token confidence" in cursive["review_reason"]


def _token(text, prob, *alternatives, **kwargs):
    return {
        "token": text, "logprob": math.log(prob), "top_logprobs": [{"token": alt} for alt in alternatives],
        **kwargs,
    }


@pytest.mark.asyncio
async def test_token_confidence_overrides_geometry_and_uses_configured_review_threshold(tmp_path, backend):
    text = "  Aster Jon\n"
    scores = [_token("  Aster", 0.95), _token(" ", 0.001), _token("J", 0.52, "J", "R", "D", "G", "B", "M"),
              _token("on", 0.75), _token("\n", 0.01)]
    backend.replies.extend([Reply({"text": text, "logprobs": scores}) for _ in range(2)])
    encoded = base64.b64encode(page_image(irregular=True)).decode()
    service = OCR(cache_dir=tmp_path / "cache")
    report = await service.ocr_page(image_base64=encoded)
    assert report["text"] == "Aster Jon"
    assert report["confidence"] == pytest.approx((0.95 + 0.52 + 0.75) / 3)
    assert report["script_hint"] == "handwritten" and report["needs_review"]
    assert "Low mean token confidence" in report["review_reason"]
    assert report["low_confidence_words"] == [
        {"text": "Jon", "prob": pytest.approx(0.52), "start": 6, "end": 9,
         "alternatives": ["Ron", "Don", "Gon", "Bon", "Mon"]},
    ]

    service = OCR(cache_dir=tmp_path / "cache", review_threshold=0.70, word_confidence_threshold=0.50)
    report = await service.ocr_page(image_base64=encoded)
    assert report["script_hint"] == "handwritten" and not report["needs_review"]
    assert "review_reason" not in report and report["low_confidence_words"] == []


@pytest.mark.asyncio
async def test_calibrated_mean_threshold_flags_blurry_page_without_low_words(tmp_path, backend):
    backend.replies.append(Reply({"text": "Legible", "logprobs": [_token("Legible", 0.972)]}))
    encoded = base64.b64encode(page_image()).decode()
    result = await OCR(cache_dir=tmp_path / "cache").ocr_page(image_base64=encoded)
    assert result["confidence"] == pytest.approx(0.972)
    assert result["low_word_rate"] == 0
    assert result["needs_review"] and "Low mean token confidence" in result["review_reason"]


@pytest.mark.asyncio
async def test_low_word_rate_flags_page_even_above_mean_threshold(tmp_path, backend):
    scores = [_token("unclear", 0.55)] + [_token(" certainty", 0.999)] * 25 + [_token(" !", 0.999)] * 10
    payload = {"text": "".join(score["token"] for score in scores), "logprobs": scores}
    backend.replies.extend([Reply(payload), Reply(payload)])
    encoded = base64.b64encode(page_image()).decode()
    result = await OCR(cache_dir=tmp_path / "cache").ocr_page(image_base64=encoded)
    assert result["confidence"] > 0.975
    assert result["low_word_rate"] == pytest.approx(1 / 26)
    assert result["needs_review"] and "High rate" in result["review_reason"]

    service = OCR(cache_dir=tmp_path / "cache", low_word_rate_threshold=0.04)
    result = await service.ocr_page(image_base64=encoded)
    assert result["low_word_rate"] == pytest.approx(1 / 26)
    assert not result["needs_review"]


@pytest.mark.asyncio
async def test_word_offsets_and_confidence_exclude_removed_tile_overlap(tmp_path, backend, monkeypatch):
    encoded = base64.b64encode(page_image()).decode()
    monkeypatch.setattr("researcher.ocr._tiles", lambda *_, **_kwargs: (
        [_Tile(encoded, False), _Tile(encoded, True), _Tile(encoded, False)], {"unit": "px"}, "printed",
    ))
    backend.replies.extend([
        Reply({
            "text": "  ```markdown\nÉdition\nshared\n```",
            "logprobs": [_token("  ```markdown\n", 0.01), _token("�", 0.9, bytes=[195]),
                         _token("�", 0.8, bytes=[137]), _token("dition", 0.95),
                         _token("\nshared\n", 0.9), _token("```", 0.01)],
        }),
        Reply({
            "text": " shared\n  Aster Jon\n",
            "logprobs": [_token(" shared\n", 0.01), _token("  Aster", 0.95),
                         _token(" Jon", 0.5, " Ron"), _token("\n", 0.01)],
        }),
        Reply({"text": " unscored "}),
    ])
    result = await OCR(cache_dir=tmp_path / "cache").ocr_page(image_base64=encoded)
    expected = "Édition\nshared\n\nAster Jon\n\nunscored"
    assert result["text"] == expected
    assert result["confidence"] == pytest.approx((0.9 + 0.8 + 0.95 + 0.9 + 0.95 + 0.5) / 6)
    assert result["low_word_rate"] == pytest.approx(1 / 5)
    assert result["low_confidence_words"] == [
        {"text": "Jon", "prob": 0.5, "start": expected.index("Jon"), "end": expected.index("Jon") + 3,
         "alternatives": ["Ron"]},
    ]


@pytest.mark.asyncio
async def test_word_report_bounds_preserve_full_offsets(tmp_path, backend):
    long_word = "x" * 70
    scores = [_token(long_word, 0.4, "y" * 80)] + [_token(" short", 0.4)] * 55
    backend.replies.append(Reply({"text": long_word + " short" * 55, "logprobs": scores}))
    encoded = base64.b64encode(page_image()).decode()
    result = await OCR(cache_dir=tmp_path / "cache").ocr_page(image_base64=encoded)
    words = result["low_confidence_words"]
    assert len(words) == 50
    assert result["low_word_rate"] == 1.0
    assert words[0] == {
        "text": long_word[:64], "prob": pytest.approx(0.4), "start": 0, "end": len(long_word),
        "alternatives": ["y" * 64],
    }


@pytest.mark.asyncio
async def test_repeat_limit_retries_tile_with_penalty(tmp_path, backend):
    backend.replies.extend([
        Reply({"error": {
            "code": "dispatcher.engine_error", "message": "prediction aborted, token repeat limit reached",
            "details": {"engine_status": 500},
        }}, 502),
        Reply({"text": "Recovered", "logprobs": [_token("Recovered", 0.99)]}),
    ])
    encoded = base64.b64encode(page_image()).decode()
    result = await OCR(cache_dir=tmp_path / "cache").ocr_page(image_base64=encoded)
    assert result["text"] == "Recovered" and result["confidence"] == pytest.approx(0.99)
    assert backend.options == [{"temperature": 0}, {"temperature": 0, "repeat_penalty": 1.1}]


@pytest.mark.asyncio
async def test_truncated_dispatch_tile_is_not_returned_as_a_transcription(tmp_path, backend):
    backend.replies.append(Reply({"text": "Partial", "stop_reason": "length"}))
    encoded = base64.b64encode(page_image()).decode()
    with pytest.raises(OCRError, match="truncated"):
        await OCR(cache_dir=tmp_path / "cache").ocr_page(image_base64=encoded)
    assert backend.options == [{"temperature": 0}]


@pytest.mark.asyncio
async def test_remote_gpu_dispatch_reply_is_accepted_by_default(tmp_path, backend):
    backend.locality = "gpu_remote"
    service = OCR(cache_dir=tmp_path / "cache")
    result = await service.ocr_page(image_base64=base64.b64encode(page_image()).decode())
    assert result["text"] == "Recognized original text"


@pytest.mark.asyncio
@pytest.mark.parametrize("locality, allowed", [
    ("cloud", None),
    ("unknown", None),
    ("gpu_remote", ["gpu_local", "cpu_local"]),
])
async def test_dispatch_reply_outside_locality_allowlist_is_rejected(tmp_path, backend, locality, allowed):
    backend.locality = locality
    config = {"ocr": {"enabled": True, "cache_dir": tmp_path / "cache"}}
    if allowed is not None:
        config["dispatch"] = {"locality_acceptable": allowed}
        backend.expected_localities = allowed
    service = OCR.from_config(config)
    with pytest.raises(_OCRBackendUnavailable, match="did not attest an allowed execution locality"):
        await service.ocr_page(image_base64=base64.b64encode(page_image()).decode())


@pytest.mark.parametrize("budget_mib, image_format", [(None, "JPEG"), (4, "PNG")])
def test_dense_tiles_fit_dispatcher_budget_without_shrinking(budget_mib, image_format):
    width, height = 1560, 880
    noise = Random(42).randbytes(width * height)
    image = Image.frombytes("L", (width, height), noise)
    source = io.BytesIO()
    image.save(source, "PNG")
    options = {"enabled": True}
    if budget_mib is not None:
        options["max_submit_bytes"] = budget_mib * 1024 * 1024
    service = OCR.from_config({"ocr": options})
    (tile,), _, _ = service._recognition_tiles(source.getvalue(), "table")
    assert len(tile.encoded) + 2048 < (budget_mib or 1) * 1024 * 1024
    with Image.open(io.BytesIO(base64.b64decode(tile.encoded))) as sent:
        assert sent.format == image_format
        assert sent.width >= width and sent.height >= height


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
    assert records[1]["needs_review"] and "No legible text recognized" in records[1]["review_reason"]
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


@pytest.mark.parametrize("enabled", [False, True])
def test_retired_ocr_url_names_the_key_to_remove(enabled):
    with pytest.raises(ValueError, match=r"Remove ocr\.url from the configuration"):
        OCR.from_config({"ocr": {"enabled": enabled, "url": "http://example.invalid"}})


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
