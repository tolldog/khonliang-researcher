"""Local GLM-OCR via the dispatcher's native Ollama endpoint."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import io
import json
import math
import os
import re
import tempfile
import threading
import time
from bisect import bisect_left, bisect_right
from collections import deque
from concurrent.futures import Future
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import accumulate
from pathlib import Path
from statistics import median
from typing import Literal

import aiohttp
import fitz
import httpx
from PIL import Image, ImageChops, ImageOps
from pymupdf import mupdf

Mode = Literal["text", "table", "formula"]
PROMPTS = {
    "text": "Text Recognition:",
    "table": "Table Recognition:",
    "formula": "Formula Recognition:",
}
# Bump when prompt, layout, output assembly, or script classification changes.
PROMPT_VERSION = "6"
_STORED_PAGE_ERROR = "OCR failed ("
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"})
DEFAULT_TEXT_THRESHOLD = 32
DEFAULT_REVIEW_THRESHOLD = 0.975
DEFAULT_WORD_CONFIDENCE_THRESHOLD = 0.6
DEFAULT_LOW_WORD_RATE_THRESHOLD = 0.03
_MAX_LOW_CONFIDENCE_WORDS = 50
_MAX_WORD_CHARS = 64
_MAX_WORD_ALTERNATIVES = 5
_TOP_LOGPROBS = _MAX_WORD_ALTERNATIVES + 1  # The chosen token is itself one of the candidates.
_WORD = re.compile(r"\S+")
_MAX_PIXELS = 40_000_000
_OLLAMA_QUEUE: deque[tuple[Future, bool]] = deque()
_OLLAMA_QUEUE_LOCK = threading.Lock()
# PyMuPDF does not support simultaneous execution on different threads.
PDF_LOCK = threading.Lock()


@asynccontextmanager
async def _ollama_slot(*, priority: bool = False):
    """Shared GPU admission; interactive queries jump the queue, never the active job."""
    ready: Future = Future()
    waiter = ready, priority
    with _OLLAMA_QUEUE_LOCK:
        if priority and _OLLAMA_QUEUE:
            # Preserve FIFO in both classes and never displace the active head.
            index = next((i for i, (_, urgent) in enumerate(_OLLAMA_QUEUE) if i and not urgent), len(_OLLAMA_QUEUE))
            _OLLAMA_QUEUE.insert(index, waiter)
        else:
            _OLLAMA_QUEUE.append(waiter)
        if len(_OLLAMA_QUEUE) == 1:
            ready.set_result(None)
    try:
        # Only this queue transitions ready, even if the awaiting task cancels.
        await asyncio.shield(asyncio.wrap_future(ready))
        yield
    finally:
        with _OLLAMA_QUEUE_LOCK:
            first = _OLLAMA_QUEUE[0] is waiter
            _OLLAMA_QUEUE.remove(waiter)
            if first and _OLLAMA_QUEUE:
                _OLLAMA_QUEUE[0][0].set_result(None)
            elif not first:
                ready.cancel()


class OCRError(RuntimeError):
    """OCR could not decode or transcribe a page."""


class _OCRBackendUnavailable(OCRError):
    """The backend failed, rather than rejecting the particular page."""


class _OCRRepeatLimit(OCRError):
    """Generation hit the inference engine's repeated-token guard."""


class OCRStore:
    """Raw Store skill requests, with the bus and skill envelopes unwrapped."""

    def __init__(self, request):
        self._request = request

    async def call(self, operation: str, args: dict, *, missing_ok: bool = False) -> dict | None:
        timeout = 600 if operation in {"blob_put", "doc_publish_extraction"} else 30
        try:
            reply = await self._request(agent_id="store-primary", operation=operation, args=args, timeout=timeout)
        except (httpx.HTTPError, ValueError) as exc:
            raise OCRError(f"Store {operation} request failed ({type(exc).__name__})") from None
        result = reply.get("result", reply)
        if not isinstance(result, dict):
            raise OCRError(f"Store {operation} returned an invalid response")
        if "error" in result:
            error = result["error"]
            if isinstance(error, dict):
                if missing_ok and error.get("code") == "not_found":
                    return None
                error = error.get("message") or error.get("code")
            raise OCRError(f"Store {operation} failed: {error}")
        return result


@dataclass(frozen=True)
class _StoredInput:
    data: bytes
    mime: str
    target: dict


def _mode(mode: str) -> None:
    if mode not in PROMPTS:
        raise ValueError("mode must be text, table, or formula")


def _render(page: fitz.Page, dpi: int) -> bytes:
    if page.rect.width * page.rect.height * (dpi / 72) ** 2 > _MAX_PIXELS:
        raise OCRError("PDF page is too large to render at the configured DPI")
    return page.get_pixmap(dpi=dpi, alpha=False, colorspace=fitz.csRGB).tobytes("png")


def _render_pdf(source: bytes | Path, page_no: int, dpi: int) -> bytes:
    try:
        with PDF_LOCK, _open_pdf(source) as doc:
            if page_no > len(doc):
                raise ValueError(f"page_no exceeds the PDF's {len(doc)} pages")
            return _render(doc[page_no - 1], dpi)
    except (mupdf.FzErrorBase, fitz.FileDataError) as exc:
        raise OCRError(f"Could not render PDF page {page_no} ({type(exc).__name__})") from None


def _open_pdf(source: bytes | Path) -> fitz.Document:
    return fitz.open(stream=source, filetype="pdf") if isinstance(source, bytes) else fitz.open(source)


def _verified_bytes(path: str, expected_sha256: str) -> bytes:
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise OCRError("Store OCR input SHA-256 mismatch")
    return data


def _stored_page_sizes(source: _StoredInput, pages: list[int], dpi: int) -> dict[int, dict]:
    if source.mime == "application/pdf":
        with PDF_LOCK, _open_pdf(source.data) as doc:
            scale = fitz.Matrix(dpi / 72, dpi / 72)
            sizes = {page: (doc[page - 1].rect * scale).irect for page in pages}
            return {page: {"width": rect.width, "height": rect.height, "unit": "px"}
                    for page, rect in sizes.items()}
    with Image.open(io.BytesIO(source.data)) as image:
        width, height = image.size
        if image.getexif().get(274) in (5, 6, 7, 8):
            width, height = height, width
        return {1: {"width": width, "height": height, "unit": "px"}}


def _store_target(path, inline, blob_id, document_id, version_id, *, page: bool) -> dict:
    for name, value in (("blob_id", blob_id), ("document_id", document_id), ("version_id", version_id)):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{name} must be a non-empty string")
    if sum(value is not None for value in (path, inline, blob_id, document_id)) != 1:
        inline_option = ", image_base64" if page else ""
        raise ValueError(f"provide exactly one of path{inline_option}, blob_id or document_id")
    selector = {key: value for key, value in (("blob_id", blob_id), ("document_id", document_id))
                if value is not None}
    if version_id is not None:
        if not selector:
            raise ValueError("version_id requires blob_id or document_id")
        selector["version_id"] = version_id
    return selector


def _extraction_page(row: dict) -> dict:
    return {
        key: row[key] for key in (
            "page_no", "text", "needs_review", "script_hint", "review_reason", "confidence", "low_confidence_words",
        ) if key in row
    }


def _pdf_count(source: bytes | Path) -> int:
    try:
        with PDF_LOCK, _open_pdf(source) as doc:
            return len(doc)
    except (mupdf.FzErrorBase, fitz.FileDataError) as exc:
        raise OCRError(f"Could not open PDF for OCR ({type(exc).__name__})") from None


def _runs(values: list[int], *, ink: bool = True) -> list[tuple[int, int]]:
    """Half-open runs of ink or whitespace in a binary projection."""
    runs = []
    start = None
    for i, value in enumerate(values):
        if bool(value) == ink:
            if start is None:
                start = i
        elif start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(values)))
    return runs


_RULE_SLOPES = tuple(math.tan(math.radians(a)) for a in (0, -0.5, 0.5, -1, 1, -1.5, 1.5))


def _horizontal_rules(mask: Image.Image) -> Image.Image | None:
    """Find long, thin runs along near-horizontal directions."""
    width, height = mask.size
    minimum_run = max(72, math.ceil(0.24 * width))
    if minimum_run > width:
        return None
    long_run = re.compile(rb"\xff{%d,}" % minimum_run)
    rules = None
    for slope in _RULE_SLOPES:
        pad = math.ceil(abs(slope) * width)
        straight = mask
        if pad:
            straight = mask.transform(
                (width, height + 2 * pad), Image.Transform.AFFINE, (1, 0, 0, slope, 1, -pad),
            )
        data = straight.tobytes()
        found = None
        for y in range(straight.height):
            start = y * width
            for run in long_run.finditer(data, start, start + width):
                a, b = run.span()
                # A broad ink stroke or solid graphic isn't a rule. Sample
                # parallel rows on both sides, allowing glyph intersections.
                if any(
                    0 <= y + offset < straight.height
                    and data.count(b"\xff", a + offset * width, b + offset * width) * 2 >= b - a
                    for offset in (-4, 4)
                ):
                    continue
                if found is None:
                    found = Image.new("L", straight.size)
                # Include one adjacent pixel for a resampled or slightly
                # off-angle rule that straddles two preview rows.
                found.paste(255, (a - start, max(0, y - 1), b - start, min(straight.height, y + 2)))
        if found is not None:
            if pad:
                found = found.transform(
                    mask.size, Image.Transform.AFFINE, (1, 0, 0, -slope, 1, pad),
                )
            rules = found if rules is None else ImageChops.lighter(rules, found)
    return rules


def _without_rules(mask: Image.Image) -> tuple[Image.Image, bool]:
    """Remove local ruling on either axis from the classification mask only."""
    horizontal = _horizontal_rules(mask)
    vertical = _horizontal_rules(mask.transpose(Image.Transpose.TRANSPOSE))
    if horizontal is not None:
        mask = ImageChops.subtract(mask, horizontal)
    if vertical is not None:
        mask = ImageChops.subtract(mask, vertical.transpose(Image.Transpose.TRANSPOSE))
    return mask, horizontal is not None or vertical is not None


def _script_hint(masks: list[Image.Image]) -> str:
    """Use baseline regularity and recurring glyph pitch, not model prose.

    Irregular geometry is ``handwritten``; too little text to judge (a short
    line, isolated marks) is ``indeterminate``. Both go to review. This is a
    triage heuristic, not a handwriting detector (e.g. neat penmanship can
    resemble type).
    """
    lines = []
    ruled = remaining_ink = False
    for mask in masks:
        mask, has_rules = _without_rules(mask)
        ruled |= has_rules
        _, ys = mask.getprojection()
        remaining_ink |= any(ys)
        for top, bottom in _runs(ys):
            if bottom - top >= 3:
                xs, _ = mask.crop((0, top, mask.width, bottom)).getprojection()
                glyphs = _runs(xs)
                if glyphs and glyphs[-1][1] - glyphs[0][0] >= 25:
                    lines.append((bottom - top, glyphs))
    if not lines:
        return "indeterminate" if remaining_ink else "printed"
    height = median(height for height, _ in lines)
    if height > 45 or sum(abs(h - height) > height * 0.35 for h, _ in lines) > len(lines) / 3:
        return "handwritten"
    starts = []
    for _, glyphs in lines:
        starts.extend(b[0] - a[0] for a, b in zip(glyphs, glyphs[1:]))
    pitches = [gap for gap in starts if height * 0.45 <= gap <= height * 1.2]
    if not ruled and len(pitches) >= 8:
        pitch = median(pitches)
        if sum(abs(gap - pitch) <= max(1, pitch * 0.12) for gap in pitches) / len(pitches) >= 0.82:
            return "typed"
    widths = [b - a for _, glyphs in lines for a, b in glyphs]
    # Joined strokes wider than the line is tall read as cursive on any page.
    if median(widths) > 1.25 * height:
        return "handwritten"
    if len(lines) < 2 or len(starts) < 2 * len(lines):
        return "indeterminate"
    return "printed"


def _encode_image(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getbuffer()).decode("ascii")


_Box = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class _Tile:
    encoded: str
    overlaps: bool
    margin: bool = False


def _margin_layout(preview: Image.Image) -> tuple[Image.Image, int, int, list[_Box]] | None:
    """Find narrow, sparse side regions with a clear gap from body text."""
    # Estimate paper from the brighter bulk, not from a global foreground/
    # background split dominated by dark type. Require more contrast when
    # the paper tones vary, to keep shadows and texture out of the projection.
    tones = list(accumulate(preview.histogram()))
    paper = bisect_right(tones, tones[-1] // 2)
    shade = bisect_right(tones, tones[-1] // 5)
    cutoff = min(225, shade - max(18, 2 * (paper - shade)))
    ink = mask = preview.point(lambda value: 255 if value < cutoff else 0)
    bounds = mask.getbbox()
    if bounds is None:
        return None

    # Only vertical rules are cleared. Horizontal rules that bridge cells
    # still block a split, and the original pixels are used for OCR.
    vertical = _horizontal_rules(mask.transpose(Image.Transpose.TRANSPOSE))
    if vertical is not None:
        mask = ImageChops.subtract(mask, vertical.transpose(Image.Transpose.TRANSPOSE))
        bounds = mask.getbbox()
        if bounds is None:
            return None
    left, top, right, bottom = bounds
    xs, _ = mask.crop(bounds).getprojection()
    width = right - left
    minimum_gap = max(6, math.ceil(0.012 * preview.width))
    gaps = sorted(
        ((a, b) for a, b in _runs(xs, ink=False) if b - a >= minimum_gap),
        key=lambda gap: gap[1] - gap[0], reverse=True,
    )

    body_left, body_right = left, right
    margins: list[_Box] = []
    for on_left in (True, False):
        for a, b in gaps:
            side_width = a if on_left else width - b
            if not 8 <= side_width <= 0.25 * width:
                continue
            note_left, note_right = (left, left + a) if on_left else (left + b, right)
            body_start, body_end = (left + b, body_right) if on_left else (body_left, left + a)
            if body_end - body_start < width / 2:
                continue
            note = mask.crop((note_left, top, note_right, bottom))
            body = mask.crop((body_start, top, body_end, bottom))
            note_bounds, body_bounds = note.getbbox(), body.getbbox()
            if note_bounds is None or body_bounds is None:
                continue
            x0, y0, x1, y1 = note_bounds
            # A second text column has comparable row coverage. Ignore
            # isolated flecks and headings that don't sit alongside the body.
            if y1 <= body_bounds[1] or y0 >= body_bounds[3]:
                continue
            _, note_rows = note.getprojection()
            _, body_rows = body.getprojection()
            if (sum(note_rows) > 0.6 * sum(body_rows)
                    or not any(end - start >= 5 for start, end in _runs(note_rows))):
                continue
            if vertical is not None:
                # A thick erased vertical rule can also punch through a
                # horizontal table rule. Reject a gap spanned by original ink.
                crossing = ImageOps.invert(ink.crop((left + a - 1, top, left + b + 1, bottom)))
                if not all(crossing.getprojection()[1]):
                    continue
            margins.append((note_left + x0, top + y0, note_left + x1, top + y1))
            body_left, body_right = body_start, body_end
            break
    if margins:
        # The main text keeps its normal reading order. Read both margins
        # after it, starting with whichever begins higher on the page.
        margins.sort(key=lambda box: (box[1], box[0]))
        return mask, body_left, body_right, margins
    return None


def _tiles(data: bytes, mode: Mode, *, single_tile: bool = False) -> tuple[list[_Tile], dict, str]:
    with Image.open(io.BytesIO(data)) as source:
        if source.width * source.height > _MAX_PIXELS:
            raise OCRError("image is too large for OCR")
        image = ImageOps.exif_transpose(source)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        elif image.mode not in {"L", "RGB"}:
            image = image.convert("RGB")
    preview = image.convert("L")
    preview.thumbnail((760, 1800))
    width, height = preview.size
    sx, sy = image.width / width, image.height / height
    size = {"width": image.width, "height": image.height, "unit": "px"}
    margin_layout = _margin_layout(preview) if mode == "text" else None
    if margin_layout is None:
        mask = body_mask = preview.point(lambda value: 255 if value < 180 else 0)
        body_left, margins = 0, []
    else:
        mask, body_left, body_right, margins = margin_layout
        body_mask = mask.crop((body_left, 0, body_right, height))
    bounds = body_mask.getbbox()
    if bounds is None:
        return [], size, "printed"
    if single_tile:
        # Photo crops already isolate an inscription.
        image.thumbnail((1780, 1480), Image.Resampling.LANCZOS)
        return [_Tile(_encode_image(image), False)], size, _script_hint([mask])
    left, top, right, bottom = bounds
    left += body_left
    right += body_left
    heading = None
    body_top = top
    ink_width = right - left
    if mode == "text":
        _, ys = body_mask.getprojection()
        # Recognize a small, isolated first block separately, before the body.
        # GLM-OCR can omit titles when given a single crop of title + body.
        gaps = [(a, b) for a, b in _runs(ys, ink=False) if top < a and b < bottom and b - a >= 3]
        heading_gap = None
        for i, (a, b) in enumerate(gaps):
            if a > top + 0.12 * ink_width:
                break
            if b - a < max(5, 0.017 * ink_width, 0.65 * (a - top)):
                continue
            following = gaps[i + 1:]
            if not following or b - a >= 1.5 * median(end - start for start, end in following):
                heading_gap = a, b
                break
        if heading_gap:
            a, body_top = heading_gap
            heading = left, top, right, a

    regions = [(left, body_top, right, bottom)]
    if mode == "text":
        xs, _ = mask.crop(regions[0]).getprojection()
        # Only split on a gutter that runs through the entire body. Don't split
        # ambiguous layouts and never split an explicit table into columns.
        gutter = max(((a, b) for a, b in _runs(xs, ink=False)
                      if a >= 0.30 * ink_width and b <= 0.70 * ink_width),
                     key=lambda run: run[1] - run[0], default=None)
        # Repeated glyph spacing in a narrow monospaced form isn't a gutter.
        if gutter and gutter[1] - gutter[0] >= max(0.025 * ink_width, 0.018 * width):
            a, b = gutter
            regions = [(left, body_top, left + a, bottom), (left + b, body_top, right, bottom)]
    script = _script_hint([mask.crop(box) for box in regions])

    tiles = []

    def append(box: _Box, overlaps: bool = False, *, margin: bool = False) -> None:
        if mask.crop(box).getbbox() is None:
            return
        x0, y0, x1, y1 = box
        crop = image.crop((math.floor(x0 * sx), math.floor(y0 * sy),
                           math.ceil(x1 * sx), math.ceil(y1 * sy)))
        # Keep adjacent regions out of the crop, but give tight text margins.
        # Bound dense high-DPI tiles without distorting their aspect ratio.
        crop.thumbnail((1780, 1480), Image.Resampling.LANCZOS)
        tiles.append(_Tile(_encode_image(ImageOps.expand(crop, border=10, fill="white")), overlaps, margin))

    def append_region(box: _Box, *, margin: bool = False) -> None:
        x0, y0, x1, y1 = box
        _, ys = mask.crop((x0, y0, x1, y1)).getprojection()
        gaps = _runs(ys, ink=False)
        band_height = min(1050, max(340, int(1350 / sy)))
        start, overlaps = 0, False
        while y1 - y0 - start > band_height:
            goal = start + band_height
            split = next(((a + b) // 2 for a, b in reversed(gaps)
                          if a >= start + band_height * 0.75 and b <= goal and b - a >= 3), None)
            append((x0, y0 + start, x1, y0 + (split if split is not None else goal)), overlaps, margin=margin)
            overlaps = split is None
            start = goal - band_height // 8 if overlaps else split
        append((x0, y0 + start, x1, y1), overlaps, margin=margin)

    if heading:
        append(heading)
    for box in regions:
        append_region(box)
    for box in margins:
        append_region(box, margin=True)
    return tiles, size, script


def _tile_span(previous: str, text: str) -> tuple[int, int]:
    """Find the kept span before calculating probabilities and page offsets."""
    start = len(text) - len(text.lstrip())
    end = len(text.rstrip())
    if start < end and previous:
        # Remove exact shared lines only at a known crop overlap. Keep
        # original line endings so the token spans still address this text.
        left, right = previous.splitlines(), text[start:end].splitlines(keepends=True)
        left_keys = [" ".join(line.split()) for line in left[-15:]]
        right_keys = [" ".join(line.split()) for line in right[:15]]
        for n in range(min(len(left_keys), len(right_keys)), 0, -1):
            if left_keys[-n:] == right_keys[:n]:
                start += sum(map(len, right[:n]))
                while start < end and text[start].isspace():
                    start += 1
                break
    return start, end


@dataclass(frozen=True, slots=True)
class _TokenScore:
    start: int
    end: int
    prob: float
    alternatives: tuple[str, ...]


def _aligned_token_scores(text: str, logprobs: list, threshold: float) -> list[_TokenScore]:
    """Translate Ollama token byte ranges into character offsets in the tile."""
    data = text.encode()
    boundaries = None
    if not text.isascii():
        boundaries = [0]
        for char in text:
            boundaries.append(boundaries[-1] + len(char.encode()))
    offset = 0
    scores = []
    for entry in logprobs:
        if offset == len(data):
            break  # A terminal token may be scored but not present in the output.
        if not isinstance(entry, dict) or not isinstance(entry.get("token"), str):
            return []
        token_bytes = entry.get("bytes")
        try:
            token = bytes(token_bytes) if isinstance(token_bytes, list) and token_bytes else entry["token"].encode()
        except (ValueError, TypeError):
            return []
        if not token:
            continue
        if not data.startswith(token, offset):
            # Unknown alignment is safer than attaching a probability to another word.
            return []
        end = offset + len(token)
        logprob = entry.get("logprob")
        if type(logprob) in (int, float) and math.isfinite(logprob):
            prob = math.exp(min(0, logprob))
            if boundaries is None:
                a, b, aligned = offset, end, True
            else:
                a, b = bisect_right(boundaries, offset) - 1, bisect_left(boundaries, end)
                aligned = boundaries[a] == offset and boundaries[b] == end
            alternatives = (
                tuple(option["token"] for option in entry["top_logprobs"][:_TOP_LOGPROBS]
                      if isinstance(option, dict) and isinstance(option.get("token"), str)
                      and option["token"] != entry["token"])
                if aligned and prob < threshold and isinstance(entry.get("top_logprobs"), list) else ()
            )
            scores.append(_TokenScore(a, b, prob, alternatives))
        offset = end
    return scores if offset == len(data) else []


def _word_alternatives(text: str, word: re.Match, scores: list[_TokenScore], threshold: float) -> list[str]:
    start, end = word.span()
    alternatives = {}
    for token in scores:
        if token.prob >= threshold:
            continue
        prefix = text[token.start:start] if token.start < start else ""
        suffix = text[end:token.end] if end < token.end else ""
        for alt in token.alternatives:
            # If a token straddles a word boundary, only substitute it when
            # the part outside this word can be left unchanged.
            if prefix:
                if prefix.isspace():
                    alt = alt.lstrip()
                elif alt.startswith(prefix):
                    alt = alt[len(prefix):]
                else:
                    continue
            if suffix:
                if suffix.isspace():
                    alt = alt.rstrip()
                elif alt.endswith(suffix):
                    alt = alt[:-len(suffix)]
                else:
                    continue
            candidate = text[start:max(start, token.start)] + alt + text[min(end, token.end):end]
            if candidate != word[0] and _WORD.fullmatch(candidate):
                alternatives[candidate[:_MAX_WORD_CHARS]] = None
                if len(alternatives) == _MAX_WORD_ALTERNATIVES:
                    return list(alternatives)
    return list(alternatives)


def _score_tile(
    text: str, start: int, end: int, logprobs: list | None, page_offset: int, threshold: float, words: list[dict],
) -> tuple[float, int, int, int]:
    scores = [score for score in _aligned_token_scores(text, logprobs, threshold)
              if start < score.end and score.start < end
              and not text[max(start, score.start):min(end, score.end)].isspace()] if logprobs else []
    index = word_count = low_count = 0
    for word in _WORD.finditer(text, start, end):
        word_text = word[0]
        if not any(char.isalnum() for char in word_text):
            continue
        word_count += 1
        while index < len(scores) and scores[index].end <= word.start():
            index += 1
        stop = index
        while stop < len(scores) and scores[stop].start < word.end():
            stop += 1
        if stop == index:
            continue
        prob = min(scores[i].prob for i in range(index, stop))
        if prob < threshold:
            low_count += 1
            if len(words) < _MAX_LOW_CONFIDENCE_WORDS:
                words.append({
                    "text": word_text[:_MAX_WORD_CHARS], "prob": prob,
                    "start": page_offset + word.start() - start, "end": page_offset + word.end() - start,
                    "alternatives": _word_alternatives(text, word, scores[index:stop], threshold),
                })
    return sum(score.prob for score in scores), len(scores), low_count, word_count


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(mode=0o700, exist_ok=True)
    out = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temp = Path(out.name)
    try:
        with out:
            out.write(text)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _read_cache(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


class OCR:
    """One configured local OCR backend for the ingest paths and bus skills."""

    def __init__(
        self, *, url: str = "http://127.0.0.1:11435", model: str = "glm-ocr:q8_0",
        dpi: int = 150, timeout_s: float = 180, max_pages: int = 20,
        cache_dir: str | Path = "data/ocr", allowed_roots: list[str | Path] | None = None,
        text_threshold: int = DEFAULT_TEXT_THRESHOLD,
        review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
        word_confidence_threshold: float = DEFAULT_WORD_CONFIDENCE_THRESHOLD,
        low_word_rate_threshold: float = DEFAULT_LOW_WORD_RATE_THRESHOLD,
        staging_dir: str | Path = "/opt/khonliang/data/documents/researcher-staging",
    ):
        if min(dpi, timeout_s, max_pages, text_threshold) <= 0:
            raise ValueError("OCR dpi, timeout_s, max_pages and text_threshold must be positive")
        thresholds = {
            "review_threshold": review_threshold, "word_confidence_threshold": word_confidence_threshold,
            "low_word_rate_threshold": low_word_rate_threshold,
        }
        for name, value in thresholds.items():
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"ocr.{name} must be between 0 and 1")
        self.review_threshold = float(review_threshold)
        self.word_confidence_threshold = float(word_confidence_threshold)
        self.low_word_rate_threshold = float(low_word_rate_threshold)
        self._confidence_version = (
            "" if (self.review_threshold, self.word_confidence_threshold, self.low_word_rate_threshold)
            == (DEFAULT_REVIEW_THRESHOLD, DEFAULT_WORD_CONFIDENCE_THRESHOLD, DEFAULT_LOW_WORD_RATE_THRESHOLD)
            else f":review={self.review_threshold}:word={self.word_confidence_threshold}:rate={self.low_word_rate_threshold}"
        )
        self.url = url.rstrip("/") + "/api/generate"
        self.model = model
        self.dpi = dpi
        self.timeout_s = timeout_s
        self.max_pages = max_pages
        self.cache_dir = Path(cache_dir).expanduser().absolute()
        if allowed_roots is not None and not isinstance(allowed_roots, list):
            raise ValueError("ocr.allowed_roots must be a list of absolute directories")
        roots = [Path(root).expanduser() for root in (allowed_roots or ())]
        if any(not root.is_absolute() for root in roots):
            raise ValueError("ocr.allowed_roots must contain only absolute directories")
        self.allowed_roots = tuple(root.resolve() for root in roots)
        self.text_threshold = text_threshold
        self.staging_dir = Path(staging_dir).expanduser().absolute()
        self.store: OCRStore | None = None

    def _model_parts(self) -> tuple[str, str]:
        if ":" in self.model.rsplit("/", 1)[-1]:
            name, tag = self.model.rsplit(":", 1)
            return name, tag
        return self.model, "latest"

    @classmethod
    def from_config(cls, config: dict) -> OCR | None:
        options = config.get("ocr")
        if not isinstance(options, dict) or not options.get("enabled", False):
            return None
        return cls(**{key: value for key, value in options.items() if key != "enabled"})

    def resolve_input(self, path: str | Path) -> Path:
        candidate = Path(path).expanduser()
        if ".." in candidate.parts:
            raise PermissionError("OCR paths must not contain traversal components")
        resolved = candidate.resolve()
        if not any(resolved.is_relative_to(root) for root in self.allowed_roots):
            raise PermissionError("OCR path is outside ocr.allowed_roots")
        return resolved

    def _input_file(self, path: str | Path) -> Path:
        resolved = self.resolve_input(path)
        if not resolved.is_file():
            raise FileNotFoundError("OCR input must be an existing regular file")
        return resolved

    async def _generate_tile(self, session: aiohttp.ClientSession, payload: dict) -> tuple[str, list | None]:
        try:
            async with session.post(self.url, json=payload, allow_redirects=False) as response:
                if response.status != 200:
                    try:
                        error = await response.json()
                    except (aiohttp.ContentTypeError, ValueError):
                        error = await response.text()
                    if isinstance(error, dict):
                        error = error.get("error")
                    if isinstance(error, str) and "repeat limit" in error.lower():
                        raise _OCRRepeatLimit("OCR backend reached the token repeat limit")
                    raise _OCRBackendUnavailable(f"OCR backend returned HTTP {response.status}")
                result = await response.json()
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            raise _OCRBackendUnavailable(f"OCR backend request failed ({type(exc).__name__})") from None
        if not isinstance(result, dict) or not isinstance(result.get("response"), str):
            raise _OCRBackendUnavailable("OCR backend did not return a transcription")
        if result.get("done_reason") == "length":
            raise OCRError("OCR backend truncated its transcription")
        tokens = result.get("logprobs")
        return result["response"], tokens if isinstance(tokens, list) else None

    async def _generate(self, session: aiohttp.ClientSession, image: str, mode: Mode) -> tuple[str, list | None]:
        payload = {
            "model": self.model, "prompt": PROMPTS[mode], "images": [image], "stream": False,
            "logprobs": True, "top_logprobs": _TOP_LOGPROBS, "options": {"temperature": 0},
        }
        try:
            return await self._generate_tile(session, payload)
        except _OCRRepeatLimit:
            try:
                return await self._generate_tile(session, {
                    **payload, "options": {"temperature": 0, "repeat_penalty": 1.1},
                })
            except _OCRBackendUnavailable:
                raise
            except OCRError as exc:
                raise OCRError(f"OCR retry after token repeat limit failed: {exc}") from None

    def _cache_key(self, data: bytes, mode: Mode) -> str:
        image_hash = hashlib.sha256(data).hexdigest()
        return hashlib.sha256(
            f"{image_hash}\0{self.model}\0{PROMPT_VERSION}\0{mode}{self._confidence_version}".encode(),
        ).hexdigest()

    def _save_page(self, entry: Path, record: dict) -> None:
        self.cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        _atomic_write(entry, json.dumps(record, ensure_ascii=False) + "\n")

    def _recognition_tiles(self, image: bytes, mode: Mode) -> tuple[list[_Tile], dict, str]:
        return _tiles(image, mode)

    async def _recognize(self, image: bytes, mode: Mode) -> tuple[str, dict, bool]:
        key = await asyncio.to_thread(self._cache_key, image, mode)
        entry = self.cache_dir / "pages" / f"{key}.json"
        record = await asyncio.to_thread(_read_cache, entry)
        if record is not None:
            return key, record, True
        async with _ollama_slot():
            # A concurrent request for the same page may have filled the cache.
            record = await asyncio.to_thread(_read_cache, entry)
            if record is not None:
                return key, record, True
            started = time.monotonic()
            try:
                tiles, size, script = await asyncio.to_thread(self._recognition_tiles, image, mode)
            except (OSError, Image.DecompressionBombError) as exc:
                raise OCRError("OCR input is not a readable image") from exc
            parts: list[str] = []
            words: list[dict] = []
            prob_sum = 0.0
            token_count = low_count = word_count = page_offset = 0
            if tiles:
                timeout = aiohttp.ClientTimeout(total=self.timeout_s)
                previous_tile_has_text = margin_heading = False
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    for tile in tiles:
                        text, logprobs = await self._generate(session, tile.encoded, mode)
                        previous = parts[-1] if tile.overlaps and previous_tile_has_text else ""
                        start, end = _tile_span(previous, text)
                        previous_tile_has_text = bool(text) and not text.isspace()
                        if start >= end:
                            continue
                        if tile.margin and not margin_heading:
                            label = "### Margin notes"
                            parts.append(label)
                            page_offset += len(label) + 2
                            margin_heading = True
                        total, count, tile_low, tile_words = _score_tile(
                            text, start, end, logprobs, page_offset, self.word_confidence_threshold, words,
                        )
                        prob_sum += total
                        token_count += count
                        low_count += tile_low
                        word_count += tile_words
                        parts.append(text[start:end])
                        page_offset += end - start + 2  # Blank line between kept tiles.
            confidence = prob_sum / token_count if token_count else None
            low_word_rate = low_count / word_count if word_count else None
            review_reason = None
            if not parts:
                review_reason = "No text recognized; verify against the source image."
            elif confidence is not None and confidence < self.review_threshold:
                review_reason = "Low mean token confidence; verify against the source image."
            elif low_word_rate is not None and low_word_rate > self.low_word_rate_threshold:
                review_reason = "High rate of low-confidence words; verify against the source image."
            elif confidence is None and script == "handwritten":
                review_reason = "Irregular line geometry and no token confidence; verify against the source image."
            record = {
                "text": "\n\n".join(parts), "model": self.model,
                "tag": self._model_parts()[1],
                "page_size": size, "seconds": round(time.monotonic() - started, 3),
                "created_at": datetime.now(timezone.utc).isoformat(), "script_hint": script,
                "confidence": confidence, "low_confidence_words": words, "low_word_rate": low_word_rate,
                "needs_review": review_reason is not None,
            }
            if review_reason is not None:
                record["review_reason"] = review_reason
            await asyncio.to_thread(self._save_page, entry, record)
        return key, record, False

    async def _locate_stored(self, selector: dict, *, registration_id: str | None = None) -> _StoredInput:
        if self.store is None:
            raise OCRError("Store OCR requires the researcher bus agent")
        location = await self.store.call("blob_locate", selector)
        mime = location["mime"]
        if mime != "application/pdf" and not mime.startswith("image/"):
            raise ValueError("OCR input must be an image or PDF")
        data = await asyncio.to_thread(_verified_bytes, location["path"], location["sha256"])
        document_id = registration_id or selector.get("document_id") or location.get("document_id")
        target = {"document_id": document_id} if document_id else {"blob_id": selector["blob_id"]}
        if "version_id" in selector:
            target["version_id"] = selector["version_id"]
        return _StoredInput(data, mime, target)

    async def _stored_pages(self, source: _StoredInput, pages: list[int], mode: Mode) -> tuple[dict, list[dict]]:
        extractor, tag = self._model_parts()
        extractor_version = f"{tag}:{PROMPT_VERSION}"
        if mode != "text":
            extractor_version += f":{mode}"
        extractor_version += self._confidence_version
        args = {**source.target, "extractor": extractor, "extractor_version": extractor_version}
        existing = await self.store.call("doc_extraction_get", {**args, "pages": pages}, missing_ok=True)
        cached = {
            row["page_no"]: row for row in existing["pages"]
            if not (row.get("review_reason") or "").startswith(_STORED_PAGE_ERROR)
        } if existing else {}
        sizes = await asyncio.to_thread(_stored_page_sizes, source, list(cached), self.dpi) if cached else {}
        rows, fresh = [], []
        for page in pages:
            if page in cached:
                record = {
                    "script_hint": "indeterminate", "confidence": None, "low_confidence_words": [], "low_word_rate": None,
                    **cached[page], "page_size": sizes[page], "seconds": 0,
                    "model": existing.get("model") or self.model, "tag": tag,
                    "created_at": existing["created_at"], "cached": True,
                }
            else:
                try:
                    image = (
                        await asyncio.to_thread(_render_pdf, source.data, page, self.dpi)
                        if source.mime == "application/pdf" else source.data
                    )
                    _, result, reused_local = await self._recognize(image, mode)
                    record = {**result, "page_no": page, "cached": reused_local}
                except _OCRBackendUnavailable:
                    raise
                except OCRError as exc:
                    record = {
                        "page_no": page, "text": "", "model": self.model, "tag": tag,
                        "page_size": None, "seconds": 0, "created_at": datetime.now(timezone.utc).isoformat(),
                        "script_hint": "indeterminate", "cached": False, "needs_review": True,
                        "confidence": None, "low_confidence_words": [], "low_word_rate": None,
                        "review_reason": f"{_STORED_PAGE_ERROR}{type(exc).__name__}): {exc}",
                    }
                fresh.append(_extraction_page(record))
            rows.append(record)
        published = await self.store.call(
            "doc_publish_extraction", {**args, "model": self.model, "pages": fresh},
        ) if fresh else existing
        sections = {s["page_no"]: {"ordinal": s["ordinal"], "body_hash": s["body_hash"]}
                    for s in published.get("sections", ())}
        for row in rows:
            section = sections.get(row["page_no"])
            if section is None:
                raise OCRError(f"Store extraction did not return a section for page {row['page_no']}")
            row["section"] = section
        return {key: published[key] for key in ("document_id", "version_id")}, rows

    async def ocr_page(
        self, *, path: str | Path | None = None, image_base64: str | None = None,
        blob_id: str | None = None, document_id: str | None = None, version_id: str | None = None,
        page_no: int | None = None, mode: Mode = "text",
    ) -> dict:
        """Return a Markdown transcription of an image or one 1-based PDF page."""
        _mode(mode)
        selector = _store_target(path, image_base64, blob_id, document_id, version_id, page=True)
        if page_no is not None and (type(page_no) is not int or page_no < 1):
            raise ValueError("page_no must be a positive integer")
        if selector:
            source = await self._locate_stored(selector)
            if source.mime == "application/pdf":
                if page_no is None:
                    raise ValueError("page_no is required for a PDF")
                total = await asyncio.to_thread(_pdf_count, source.data)
                if page_no > total:
                    raise ValueError(f"page_no exceeds the PDF's {total} pages")
            elif page_no is not None:
                raise ValueError("page_no is only for PDF input")
            identity, (row,) = await self._stored_pages(source, [page_no or 1], mode)
            return {**row, **identity}
        if path is not None:
            source = await asyncio.to_thread(self._input_file, path)
            if source.suffix.lower() == ".pdf":
                if page_no is None:
                    raise ValueError("page_no is required for a PDF")
                image = await asyncio.to_thread(_render_pdf, source, page_no, self.dpi)
            else:
                if source.suffix.lower() not in IMAGE_SUFFIXES:
                    raise ValueError("OCR input must be an image or PDF")
                if page_no is not None:
                    raise ValueError("page_no is only for PDF input")
                image = await asyncio.to_thread(source.read_bytes)
        else:
            if page_no is not None:
                raise ValueError("page_no is only for PDF input")
            try:
                image = await asyncio.to_thread(base64.b64decode, image_base64, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("image_base64 must be a base64-encoded image") from exc
        _, result, cached = await self._recognize(image, mode)
        return {**result, "page_no": page_no or 1, "cached": cached}

    async def ocr_pdf_bytes(self, data: bytes, page_no: int) -> dict:
        """Ingest-only path: the fetcher already owns the PDF bytes."""
        image = await asyncio.to_thread(_render_pdf, data, page_no, self.dpi)
        _, result, _ = await self._recognize(image, "text")
        return result

    def _document_sources(self, path: str | Path, start_page: int) -> tuple[Path, list[Path] | None, int]:
        source = self.resolve_input(path)
        pages = None
        if source.is_dir():
            pages = sorted((p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES),
                           key=lambda p: ([int(s) if s.isdecimal() else s.casefold()
                                           for s in re.split(r"(\d+)", p.name)], p.name))
            total = len(pages)
        elif source.suffix.lower() == ".pdf" and source.is_file():
            total = _pdf_count(source)
        else:
            raise ValueError("ocr_document requires a PDF or a directory of images")
        if not total:
            raise ValueError("OCR document has no pages")
        if start_page > total:
            raise ValueError(f"start_page must be between 1 and {total}")
        if pages is not None:
            start = start_page - 1
            pages = [self._input_file(pages[i]) for i in range(start, min(total, start + self.max_pages))]
        return source, pages, total

    async def _stored_document(
        self, selector: dict, mode: Mode, start_page: int, *, registration_id: str | None = None,
    ) -> dict:
        source = await self._locate_stored(selector, registration_id=registration_id)
        total = await asyncio.to_thread(_pdf_count, source.data) if source.mime == "application/pdf" else 1
        if not total:
            raise ValueError("OCR document has no pages")
        if start_page > total:
            raise ValueError(f"start_page must be between 1 and {total}")
        end_page = min(total, start_page + self.max_pages - 1)
        identity, rows = await self._stored_pages(source, list(range(start_page, end_page + 1)), mode)
        return {
            **identity, "pages": rows, "total_pages": total, "processed_pages": len(rows),
            "cached_pages": sum(row["cached"] for row in rows),
            "needs_review_pages": [row["page_no"] for row in rows if row["needs_review"]],
            "start_page": start_page, "end_page": end_page,
            "next_start_page": end_page + 1 if end_page < total else None,
            "truncated": end_page < total,
        }

    async def ocr_registered_pdf(self, *, blob_id: str, document_id: str) -> dict:
        """OCR ingest's first chunk against the registration returned by blob_put."""
        return await self._stored_document({"blob_id": blob_id}, "text", 1, registration_id=document_id)

    async def ocr_document(
        self, *, path: str | Path | None = None, blob_id: str | None = None,
        document_id: str | None = None, version_id: str | None = None,
        mode: Mode = "text", start_page: int = 1,
    ) -> dict:
        """Transcribe a chunk starting at a 1-based page and persist its results."""
        _mode(mode)
        selector = _store_target(path, None, blob_id, document_id, version_id, page=False)
        if type(start_page) is not int or start_page < 1:
            raise ValueError("start_page must be a positive integer")
        if selector:
            return await self._stored_document(selector, mode, start_page)
        pdf, images, total = await asyncio.to_thread(self._document_sources, path, start_page)
        end_page = min(total, start_page + self.max_pages - 1)
        rows, keys, cached_pages = [], [], 0
        for page_no in range(start_page, end_page + 1):
            if images is None:
                image = await asyncio.to_thread(_render_pdf, pdf, page_no, self.dpi)
            else:
                image = await asyncio.to_thread(images[page_no - start_page].read_bytes)
            key, record, cached = await self._recognize(image, mode)
            keys.append(key)
            rows.append({"page_no": page_no, **record})
            cached_pages += cached
        document_key = hashlib.sha256("\n".join(keys).encode()).hexdigest()
        # Chunks with identical images can have different absolute page
        # numbers. Keep the existing filename for chunks starting at page 1.
        if start_page != 1:
            document_key = f"{document_key}-{start_page}"
        sidecar = self.cache_dir / "documents" / f"{document_key}.jsonl"

        def write_sidecar() -> None:
            if not sidecar.exists():
                _atomic_write(sidecar, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))

        await asyncio.to_thread(write_sidecar)
        return {"sidecar_path": str(sidecar), "total_pages": total, "processed_pages": len(rows),
                "cached_pages": cached_pages, "needs_review_pages": [r["page_no"] for r in rows if r["needs_review"]],
                "start_page": start_page, "end_page": end_page,
                "next_start_page": end_page + 1 if end_page < total else None,
                "truncated": end_page < total}


def fetch_options(pipeline) -> dict:
    """Only forward the optional OCR service when enabled."""
    ocr = getattr(pipeline, "ocr", None)
    return {"ocr": ocr} if ocr is not None else {}
