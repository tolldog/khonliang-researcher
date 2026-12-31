"""Measure live GLM-OCR character error rate on synthetic pages only."""

import argparse
import asyncio
import re
import runpy
import tempfile
from pathlib import Path

import yaml
from bs4 import BeautifulSoup

from researcher.ocr import OCR, OCRError


FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "ocr" / "synthetic.py"
SCRIPT_FONTS = (
    Path("/usr/share/fonts/truetype/dancingscript/DancingScript-Regular.ttf"),
    Path("/usr/share/fonts/truetype/pacifico/Pacifico-Regular.ttf"),
    Path("/usr/share/fonts/opentype/urw-base35/Z003-MediumItalic.otf"),
    Path("/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf"),
)
GATED = {"printed", "typed"}


def normalized(text: str, table: bool = False) -> str:
    """Ignore layout/Markdown markup; keep case, punctuation and word spaces."""
    if table:
        if re.search(r"<(?:table|tr|td)\b", text, re.I):
            text = BeautifulSoup(text, "html.parser").get_text(" ")
        else:
            text = re.sub(r"(?m)^\s*\|?\s*:?-{2,}[-:| ]*$", "", text).replace("|", " ")
    text = re.sub(r"(?m)^ {0,3}#{1,6} +|^```[^\n]*$", "", text)
    text = re.sub(r"\*\*(.*?)\*\*|__(.*?)__", lambda m: m[1] or m[2] or "", text)
    return " ".join(text.split())


def edit_distance(expected: str, predicted: str) -> int:
    previous = list(range(len(predicted) + 1))
    for i, a in enumerate(expected, 1):
        row = [i]
        for j, b in enumerate(predicted, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (a != b)))
        previous = row
    return previous[-1]


async def evaluate(args: argparse.Namespace) -> int:
    options = {}
    if args.config:
        data = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
        options.update(data.get("ocr") or {})
    if args.url:
        options["url"] = args.url
    if args.model:
        options["model"] = args.model
    font = args.script_font or next((p for p in SCRIPT_FONTS if p.is_file()), None)
    if font is not None and not font.is_file():
        raise SystemExit(f"Script font not found: {font}")

    success = True
    with tempfile.TemporaryDirectory(prefix="researcher-ocr-eval-") as work:
        folder = Path(work)
        # Use a fresh cache so every run measures the current live backend.
        options.update(enabled=True, allowed_roots=[folder], cache_dir=folder / "cache")
        service = OCR.from_config({"ocr": options})
        make_samples = runpy.run_path(str(FIXTURES))["make_samples"]
        for sample in make_samples(folder, font):
            try:
                result = await service.ocr_page(path=sample.path, page_no=1, mode=sample.mode)
            except (OCRError, OSError, ValueError) as exc:
                print(f"{sample.name:<12} ERROR: {exc}", flush=True)
                if sample.name in GATED:
                    success = False
                continue
            ref = normalized(sample.reference, table=sample.mode == "table")
            predicted = normalized(result["text"], table=sample.mode == "table")
            errors = edit_distance(ref, predicted)
            cer = errors / len(ref)
            gated = sample.name in GATED
            success &= not gated or cer < 0.03
            verdict = ("PASS" if cer < 0.03 else "FAIL") if gated else "report only"
            print(f"{sample.name:<12} CER={cer:6.2%} ({errors}/{len(ref)})  "
                  f"{verdict}; {result['seconds']:.1f}s; script={result['script_hint']} "
                  f"review={result['needs_review']}", flush=True)
            if args.show_text:
                print(f"Reference:\n{ref}\nOCR:\n{predicted}", flush=True)
        if font is None:
            print("handwriting  SKIP (no script font; pass --script-font)")
    return 0 if success else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Read the ocr block of a YAML config")
    parser.add_argument("--url", help="Override the dispatcher base URL")
    parser.add_argument("--model", help="Override the Ollama model tag")
    parser.add_argument("--script-font", type=Path, help="Cursive/script .ttf or .otf file")
    parser.add_argument("--show-text", action="store_true", help="Show reference and OCR text")
    raise SystemExit(asyncio.run(evaluate(parser.parse_args())))


if __name__ == "__main__":
    main()
