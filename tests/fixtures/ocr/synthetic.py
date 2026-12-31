"""Synthetic OCR fixtures and reading-order references. No source records."""

from dataclasses import dataclass
from pathlib import Path

import fitz


@dataclass(frozen=True)
class Sample:
    name: str
    path: Path
    reference: str
    mode: str = "text"


def _lines(page, x, y, lines, *, font="helv", size=12, step=18):
    for i, line in enumerate(lines):
        page.insert_text((x, y + i * step), line, fontname=font, fontsize=size)


def make_samples(folder: Path, script_font: Path | None = None) -> list[Sample]:
    """Write one-page PDFs; OCR rasterizes them at the configured DPI."""
    samples = []
    heading = "RIVER COUNTY GAZETTE"
    left = (
        "A new footbridge crosses the creek near",
        "the old road. The town opened the bridge",
        "on Saturday morning, after the rain had",
        "stopped. A crowd gathered on both banks",
        "to watch the first wagon roll across.",
        "The stone piers were laid in April. Each",
        "block came from the quarry on Pine Hill.",
        "The builder kept a daily record of loads",
        "and wages, now stored at the town hall.",
        "A narrow path continues east from here",
        "through an orchard and into the woods.",
    )
    right = (
        "The reading room opens at nine each day",
        "except Sunday. The new shelves hold maps",
        "and back issues of the weekly paper.",
        "Visitors may copy an entry at the desk.",
        "A list of street names and lot numbers",
        "hangs beside the door, with a small map.",
        "The librarian plans to add an index of",
        "trades and firms before the end of June.",
        "A separate shelf has weather reports.",
        "They begin in 1872 and show each day's",
        "high and low, as well as any rainfall.",
    )
    with fitz.open() as doc:
        page = doc.new_page(width=612, height=792)
        _lines(page, 155, 86, [heading], font="hebo", size=22)
        _lines(page, 56, 143, left, font="tiro", size=13)
        _lines(page, 324, 143, right, font="tiro", size=13)
        path = folder / "printed.pdf"
        doc.save(path)
        samples.append(Sample("printed", path, "\n".join([heading, *left, *right])))

    heading = "STANDARD LEASE FORM"
    body = (
        "FILE NO. 042-B                    COPY 2",
        "DATE: 17 OCTOBER 1936",
        "PREMISES: STORE ROOM 3, EAST BUILDING",
        "TERM: SIX MONTHS FROM THE DATE ABOVE.",
        "RENT: TWELVE DOLLARS PER MONTH, DUE ON THE FIRST.",
        "THE ROOM IS TO BE USED FOR STORAGE ONLY.",
        "NO CHANGES TO THE DOORS OR WINDOWS ARE PERMITTED.",
        "THE TENANT SHALL RETURN BOTH KEYS AT THE END OF TERM.",
        "A COPY OF THIS FORM IS KEPT AT THE OFFICE.",
        "ALL NOTICES SHALL BE DELIVERED IN WRITING.",
        "THE SIGNED FORM MUST BE FILED BEFORE OCCUPANCY.",
    )
    with fitz.open() as doc:
        page = doc.new_page(width=612, height=792)
        _lines(page, 90, 85, [heading], font="cour", size=16)
        _lines(page, 90, 143, body, font="cour", size=12, step=24)
        path = folder / "typed.pdf"
        doc.save(path)
        samples.append(Sample("typed", path, "\n".join([heading, *body])))

    ledger = (
        ("Date", "Item", "Quantity", "Amount"),
        ("Apr 03", "Oak planks", "16", "$12.80"),
        ("Apr 04", "Iron nails", "40", "$3.20"),
        ("Apr 07", "Lamp oil", "6", "$4.50"),
        ("Apr 12", "Canvas", "11", "$8.25"),
        ("Apr 21", "Rope", "20", "$6.00"),
        ("Apr 28", "Glass panes", "9", "$9.00"),
    )
    with fitz.open() as doc:
        page = doc.new_page(width=612, height=792)
        grid = (60, 170, 320, 435, 552)
        y = 110
        for x in grid:
            page.draw_line((x, y), (x, y + 30 * len(ledger)), width=0.6)
        for row in ledger:
            page.draw_line((grid[0], y), (grid[-1], y), width=0.6)
            for x, value in zip(grid, row):
                _lines(page, x + 9, y + 19, [value])
            y += 30
        page.draw_line((grid[0], y), (grid[-1], y), width=0.6)
        path = folder / "ledger.pdf"
        doc.save(path)
        samples.append(Sample("ledger", path, "\n".join(" ".join(row) for row in ledger), "table"))

    if script_font is not None:
        notes = (
            "The water rose above the west gate.",
            "I sent for more rope in the afternoon.",
            "Please leave the basket on the step.",
            "We will bring it home when the road dries.",
        )
        with fitz.open() as doc:
            page = doc.new_page(width=612, height=792)
            page.insert_font(fontname="Hand", fontfile=str(script_font))
            for i, note in enumerate(notes):
                start = fitz.Point(65 + (i % 2) * 11, 125 + i * 41)
                page.insert_text(start, note, fontname="Hand", fontsize=19 + i % 3,
                                 morph=(start, fitz.Matrix((-1) ** i * 1.7)))
            path = folder / "handwriting.pdf"
            doc.save(path)
            samples.append(Sample("handwriting", path, "\n".join(notes)))
    return samples
