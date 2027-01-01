"""Compare installed vision models on Store photos via researcher-primary.

Manifest: [{"blob_id": "blob_…", "expected": {"photo_format": "cabinet_card",
 "era_estimate": {"from_year": 1890, "to_year": 1910}, "inscriptions": ["Studio"],
 "studio": {"name": "Studio", "city": null}}}]. Any unknown answer may be omitted.
Set `unsupported_fields` on individual report rows, then use --score REPORT to
reprint the table without inference. Keep manifests and reports outside the repo.
"""

import argparse
import json
import statistics
import unicodedata
from pathlib import Path

import httpx
from khonliang_bus.context import bus_request_fields, bus_request_headers

MODELS = ("gemma4:12b", "qwen3.5:9b")
FIELDS = ("photo_format", "era_estimate", "inscriptions", "studio_name", "studio_city")


def normalized(text: str | None) -> str:
    return " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())


def field_scores(expected: dict, prediction: dict) -> dict[str, bool]:
    scores = {}
    if "photo_format" in expected:
        scores["photo_format"] = expected["photo_format"] == prediction["photo_format"]["format"]
    if "era_estimate" in expected:
        reference, actual = expected["era_estimate"], prediction["era_estimate"]
        ref_start, ref_end = (reference[k] for k in ("from_year", "to_year"))
        start, end = (actual[k] for k in ("from_year", "to_year"))
        # Inclusive interval IoU prevents a very wide range from scoring by overlap alone.
        scores["era_estimate"] = start is not None and (
            max(0, min(ref_end, end) - max(ref_start, start) + 1)
            / (max(ref_end, end) - min(ref_start, start) + 1) >= 0.5
        )
    if "inscriptions" in expected:
        expected_text = normalized(" ".join(expected["inscriptions"]))
        recognized = normalized(" ".join(item["text"] for item in prediction["inscriptions"] if item["text"]))
        scores["inscriptions"] = expected_text == recognized
    for field in ("name", "city"):
        if field in expected.get("studio", {}):
            scores[f"studio_{field}"] = normalized(expected["studio"][field]) == normalized(prediction["studio"][field])
    return scores


def run(args) -> list[dict]:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = []
    with httpx.Client(timeout=args.timeout + 5, follow_redirects=False) as client:
        for model in args.models:
            for entry in manifest:
                blob_id, expected = entry["blob_id"], entry.get("expected", {})
                row = {"model": model, "blob_id": blob_id, "expected": expected, "unsupported_fields": None}
                try:
                    response = client.post(args.bus.rstrip("/") + "/v1/request", headers=bus_request_headers(), json={
                        "agent_id": "researcher-primary", "operation": "describe_photo", "timeout": args.timeout,
                        "args": {"blob_id": blob_id, "model": model, "prompt_profile": args.prompt_profile},
                        **bus_request_fields(),
                    })
                    response.raise_for_status()
                    envelope = response.json()
                    prediction = envelope.get("result", envelope)
                    if isinstance(prediction, dict) and prediction.get("redacted") == "private":
                        row["error"] = "Private photo description was redacted by the bus origin gate"
                    elif not isinstance(prediction, dict) or "description" not in prediction:
                        row["error"] = prediction.get("error", "No description returned") if isinstance(prediction, dict) else "No description returned"
                    else:
                        row.update(prediction=prediction, field_scores=field_scores(expected, prediction))
                except (httpx.HTTPError, ValueError) as exc:
                    row["error"] = type(exc).__name__
                rows.append(row)
    return rows


def print_table(rows: list[dict]) -> None:
    headers = ("model", *FIELDS, "unsupported", "sec/photo", "timed", "errors")
    print(" | ".join(headers))
    for model in dict.fromkeys(row["model"] for row in rows):
        model_rows = [row for row in rows if row["model"] == model]
        completed = [row for row in model_rows if "prediction" in row]
        reviews = [row["unsupported_fields"] for row in completed if row["unsupported_fields"] is not None]
        timings = [row["prediction"]["seconds"] for row in completed if row["prediction"]["measured_inference"]]
        accuracy = []
        for field in FIELDS:
            values = [row["field_scores"][field] for row in completed if field in row["field_scores"]]
            accuracy.append(f"{sum(values)}/{len(values)}" if values else "—")
        flags = f"{sum(len(set(review)) for review in reviews)} ({len(reviews)}/{len(completed)} reviewed)" if reviews else "pending"
        print(" | ".join([model, *accuracy, flags, f"{statistics.mean(timings):.2f}" if timings else "—",
                          str(len(timings)), str(len(model_rows) - len(completed))]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path)
    mode.add_argument("--score", type=Path)
    parser.add_argument("--output", type=Path, help="Required in manifest mode; JSON report for manual review")
    parser.add_argument("--models", nargs=2, default=MODELS)
    parser.add_argument("--bus", default="http://127.0.0.1:8788")
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--prompt-profile", choices=("historical", "general"), default="historical")
    args = parser.parse_args()
    if args.manifest:
        if args.output is None:
            parser.error("--output is required with --manifest")
        rows = run(args)
        # Reports can contain private inscriptions: use exclusive, owner-only output.
        import os

        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as report:
            json.dump(rows, report, ensure_ascii=False, indent=2)
            report.write("\n")
    else:
        rows = json.loads(args.score.read_text(encoding="utf-8"))
    print_table(rows)


if __name__ == "__main__":
    main()
