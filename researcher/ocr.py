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
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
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
PROMPT_VERSION = "5"
_STORED_PAGE_ERROR = "OCR failed ("
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"})
DEFAULT_TEXT_THRESHOLD = 32
_MAX_PIXELS = 40_000_000
_OLLAMA_QUEUE: deque[Future] = deque()
_OLLAMA_QUEUE_LOCK = threading.Lock()
# PyMuPDF does not support simultaneous execution on different threads.
PDF_LOCK = threading.Lock()


@asynccontextmanager
async def _ollama_slot():
    """FIFO async GPU admission shared even by ingests on different event loops."""
    ready: Future = Future()
    with _OLLAMA_QUEUE_LOCK:
        _OLLAMA_QUEUE.append(ready)
        if len(_OLLAMA_QUEUE) == 1:
            ready.set_result(None)
    try:
        # Only this queue transitions ready, even if the awaiting task cancels.
        await asyncio.shield(asyncio.wrap_future(ready))
        yield
    finally:
        with _OLLAMA_QUEUE_LOCK:
            first = _OLLAMA_QUEUE[0] is ready
            _OLLAMA_QUEUE.remove(ready)
            if first and _OLLAMA_QUEUE:
                _OLLAMA_QUEUE[0].set_result(None)
            elif not first:
                ready.cancel()


class OCRError(RuntimeError):
    """OCR could not decode or transcribe a page."""


class _OCRBackendUnavailable(OCRError):
    """The backend failed, rather than rejecting the particular page."""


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
    # Triage, not a model probability. Preserve both the signal and the explanation.
    confidence = 0.0 if not row["text"].strip() else 0.5 if row["needs_review"] else 0.9
    return {**{key: row[key] for key in ("page_no", "text", "needs_review", "script_hint", "review_reason")
               if key in row}, "confidence": confidence}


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


_MIN_LINE_WIDTH = 25


def _script_blocks(mask: Image.Image) -> Iterator[tuple[Image.Image, list[tuple[int, int]]]]:
    """Yield ink blocks and their line runs for classification, not OCR crops."""
    bounds = mask.getbbox()
    if bounds is None:
        return
    if bounds != (0, 0, mask.width, mask.height):
        mask = mask.crop(bounds)
    width, height = mask.size
    xs, ys = mask.getprojection()
    lines = _runs(ys)

    # Separate stacked layouts at bands markedly wider than line spacing.
    # Regularly spaced sparse rows (for example in a ruled table) stay together.
    if len(lines) > 2:
        gaps = sorted(top - bottom for (_, bottom), (top, _) in zip(lines, lines[1:]))
        normal_gap = gaps[(len(gaps) - 1) // 3]
        band = max(
            ((bottom, top) for (a, bottom), (top, b) in zip(lines, lines[1:])
             if top - bottom >= max(8, 1.75 * normal_gap, 1.5 * min(bottom - a, b - top))),
            key=lambda pair: pair[1] - pair[0], default=None,
        )
        if band:
            bottom, top = band
            yield from _script_blocks(mask.crop((0, 0, width, bottom)))
            yield from _script_blocks(mask.crop((0, top, width, height)))
            return

    # The trimmed projection guarantees ink on both sides of these gutters.
    # Keep both sides wide enough to measure, so terminal glyph gaps do not
    # peel fragments off an otherwise readable line.
    gutter_width = max(8, math.ceil(0.015 * width))
    gutter = max(
        ((left, right) for left, right in _runs(xs, ink=False)
         if left >= _MIN_LINE_WIDTH and width - right >= _MIN_LINE_WIDTH and right - left >= gutter_width),
        key=lambda pair: pair[1] - pair[0], default=None,
    )
    if gutter:
        left, right = gutter
        yield from _script_blocks(mask.crop((0, 0, left, height)))
        yield from _script_blocks(mask.crop((right, 0, width, height)))
        return
    yield mask, lines


def _block_script(mask: Image.Image, line_runs: list[tuple[int, int]], ruled: bool) -> str:
    lines = []
    for top, bottom in line_runs:
        if bottom - top >= 3:
            xs, _ = mask.crop((0, top, mask.width, bottom)).getprojection()
            glyphs = _runs(xs)
            if glyphs and glyphs[-1][1] - glyphs[0][0] >= _MIN_LINE_WIDTH:
                lines.append((bottom - top, glyphs))
    if not lines:
        return "indeterminate"

    height = median(height for height, _ in lines)
    if sum(abs(h - height) > height * 0.35 for h, _ in lines) > len(lines) / 3:
        return "handwritten"
    starts = [b[0] - a[0] for _, glyphs in lines for a, b in zip(glyphs, glyphs[1:])]
    if not ruled:
        pitches = [gap for gap in starts if height * 0.45 <= gap <= height * 1.2]
        if len(pitches) >= 8:
            pitch = median(pitches)
            if sum(abs(gap - pitch) <= max(1, pitch * 0.12) for gap in pitches) / len(pitches) >= 0.82:
                return "typed"
    # An isolated joined stroke can still be positive cursive evidence.
    # Multi-line blocks instead need variation in their own line heights.
    if len(lines) == 1 and median(b - a for a, b in lines[0][1]) > 1.25 * height:
        return "handwritten"
    if len(lines) < 2 or len(starts) < 2 * len(lines):
        return "indeterminate"
    return "printed"


def _script_hint(masks: list[Image.Image]) -> str:
    """Triage script using each block's line geometry and inked area."""
    areas = dict.fromkeys(("handwritten", "indeterminate", "printed", "typed"), 0)
    ruled = False
    for mask in masks:
        mask, has_rules = _without_rules(mask)
        ruled |= has_rules
        for block, lines in _script_blocks(mask):
            areas[_block_script(block, lines, has_rules)] += block.histogram()[255]
    total = sum(areas.values())
    if areas["handwritten"] * 2 > total:
        return "handwritten"
    if areas["printed"] or areas["typed"] or not total:
        return "typed" if not ruled and areas["typed"] > areas["printed"] else "printed"
    return "indeterminate"


def _encode_image(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getbuffer()).decode("ascii")


def _tiles(data: bytes, mode: Mode) -> tuple[list[tuple[str, bool]], dict, str]:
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
    mask = preview.point(lambda value: 255 if value < 180 else 0)
    width, height = mask.size
    sx, sy = image.width / width, image.height / height
    size = {"width": image.width, "height": image.height, "unit": "px"}
    bounds = mask.getbbox()
    if bounds is None:
        return [], size, "printed"
    left, top, right, bottom = bounds
    heading = None
    body_top = top
    ink_width = right - left
    if mode == "text":
        _, ys = mask.getprojection()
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

    def append(box: tuple[int, int, int, int], overlaps: bool = False) -> None:
        if mask.crop(box).getbbox() is None:
            return
        x0, y0, x1, y1 = box
        crop = image.crop((math.floor(x0 * sx), math.floor(y0 * sy),
                           math.ceil(x1 * sx), math.ceil(y1 * sy)))
        # Keep adjacent regions out of the crop, but give tight text margins.
        # Bound dense high-DPI tiles without distorting their aspect ratio.
        crop.thumbnail((1780, 1480), Image.Resampling.LANCZOS)
        tiles.append((_encode_image(ImageOps.expand(crop, border=10, fill="white")), overlaps))

    if heading:
        append(heading)
    for x0, y0, x1, y1 in regions:
        _, ys = mask.crop((x0, y0, x1, y1)).getprojection()
        gaps = _runs(ys, ink=False)
        band_height = min(1050, max(340, int(1350 / sy)))
        start, overlaps = 0, False
        while y1 - y0 - start > band_height:
            goal = start + band_height
            split = next(((a + b) // 2 for a, b in reversed(gaps)
                          if a >= start + band_height * 0.75 and b <= goal and b - a >= 3), None)
            append((x0, y0 + start, x1, y0 + (split if split is not None else goal)), overlaps)
            overlaps = split is None
            start = goal - band_height // 8 if overlaps else split
        append((x0, y0 + start, x1, y1), overlaps)
    return tiles, size, script


def _join_tiles(parts: list[str], text: str, overlaps: bool) -> None:
    if not text:
        return
    if overlaps and parts:
        # Only remove exact shared lines at a known crop overlap, never global
        # repeats (a ledger can legitimately repeat the same value many times).
        left, right = parts[-1].splitlines(), text.splitlines()
        line_key = lambda line: " ".join(line.split())
        for n in range(min(len(left), len(right), 15), 0, -1):
            if [line_key(line) for line in left[-n:]] == [line_key(line) for line in right[:n]]:
                text = "\n".join(right[n:]).strip()
                break
    if text:
        parts.append(text)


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
        staging_dir: str | Path = "/opt/khonliang/data/documents/researcher-staging",
    ):
        if min(dpi, timeout_s, max_pages, text_threshold) <= 0:
            raise ValueError("OCR dpi, timeout_s, max_pages and text_threshold must be positive")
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

    async def _generate(self, session: aiohttp.ClientSession, image: str, mode: Mode) -> str:
        payload = {"model": self.model, "prompt": PROMPTS[mode], "images": [image],
                   "stream": False, "options": {"temperature": 0}}
        try:
            async with session.post(self.url, json=payload, allow_redirects=False) as response:
                if response.status != 200:
                    raise _OCRBackendUnavailable(f"OCR backend returned HTTP {response.status}")
                result = await response.json()
        except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
            raise _OCRBackendUnavailable(f"OCR backend request failed ({type(exc).__name__})") from None
        if not isinstance(result, dict) or not isinstance(result.get("response"), str):
            raise _OCRBackendUnavailable("OCR backend did not return a transcription")
        if result.get("done_reason") == "length":
            raise OCRError("OCR backend truncated its transcription")
        return result["response"].strip()

    def _cache_key(self, data: bytes, mode: Mode) -> str:
        image_hash = hashlib.sha256(data).hexdigest()
        return hashlib.sha256(f"{image_hash}\0{self.model}\0{PROMPT_VERSION}\0{mode}".encode()).hexdigest()

    def _save_page(self, entry: Path, record: dict) -> None:
        self.cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        _atomic_write(entry, json.dumps(record, ensure_ascii=False) + "\n")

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
                tiles, size, script = await asyncio.to_thread(_tiles, image, mode)
            except (OSError, Image.DecompressionBombError) as exc:
                raise OCRError("OCR input is not a readable image") from exc
            parts: list[str] = []
            if tiles:
                timeout = aiohttp.ClientTimeout(total=self.timeout_s)
                previous_tile_has_text = False
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    for encoded, overlaps in tiles:
                        text = await self._generate(session, encoded, mode)
                        _join_tiles(parts, text, overlaps and previous_tile_has_text)
                        previous_tile_has_text = bool(text)
            review_reason = None
            if not parts:
                review_reason = "No text recognized; verify against the source image."
            elif script == "handwritten":
                review_reason = "Irregular line geometry; verify against the source image."
            elif script == "indeterminate":
                review_reason = "Too little text to judge the script; verify against the source image."
            record = {
                "text": "\n\n".join(parts), "model": self.model,
                "tag": self._model_parts()[1],
                "page_size": size, "seconds": round(time.monotonic() - started, 3),
                "created_at": datetime.now(timezone.utc).isoformat(), "script_hint": script,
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
                    "script_hint": "indeterminate", **cached[page], "page_size": sizes[page], "seconds": 0,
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
                        "review_reason": f"{_STORED_PAGE_ERROR}{type(exc).__name__}): {exc}",
                    }
                extraction_page = _extraction_page(record)
                record["confidence"] = extraction_page["confidence"]
                fresh.append(extraction_page)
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
