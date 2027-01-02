# khonliang-researcher

Research ingestion and evidence service for the khonliang workspace.

Researcher discovers papers and other source material, ingests local documents, distills content into summaries and triples, builds concept views, and exposes compact evidence-oriented skills through the bus/MCP surface.

## Current Role

Researcher is the evidence layer:

- fetch papers, PDFs, HTML, Markdown, and informal ideas
- distill sources into summaries, concept triples, and project relevance scores
- build concept trees, paths, matrices, taxonomies, and project applicability briefs
- keep paper and evidence references resolvable

Researcher is not the active feature-request lifecycle owner. Use `khonliang-developer` for FR promotion, dependencies, status, milestones, specs, work units, git/GitHub workflow, and repo hygiene.

## Runtime Shape

The active agent path is:

1. `khonliang-bus` runs the shared bus and MCP adapter.
2. Researcher starts as an agent and registers skills with the bus.
3. Developer and other sessions request researcher skills through the bus.
4. Researcher returns compact responses by default; callers ask for `detail=full` only when needed.

Direct MCP entrypoints remain available for local debugging, but the bus is the preferred integration surface.

## Setup

Create a virtual environment and install the package:

```sh
python -m venv .venv
.venv/bin/python -m pip install -e .
```

Copy and edit the config:

```sh
cp config.example.yaml config.yaml
```

`config.yaml` is local-only. It may contain machine paths, local database locations, and private project mappings. Prefer GitHub repository URLs in project config when the agent should be portable across sessions.

## Running

Start the researcher server directly for local debugging:

```sh
.venv/bin/python -m researcher.server --config /absolute/path/to/config.yaml
```

For normal khonliang usage, start researcher through the bus/developer workflow so its skills are registered and discoverable by other agents.

## Common Workflows

Ingest a local document:

```sh
.venv/bin/python -m researcher.cli --config config.yaml ingest-file /path/to/document.pdf
```

Distill queued sources:

```sh
.venv/bin/python -m researcher.cli --config config.yaml distill --all
```

Where paper URLs are fetched from (configured under `fetcher:` in `config.example.yaml`):

- A URL or bare `doi:10.x/...` with a DOI is looked up in OpenAlex, then Semantic Scholar, and the arXiv copy (else an open-access PDF) is fetched instead of the publisher page.
- Site adapters handle arXiv, Hugging Face papers (as the arXiv paper) and model/dataset/Space pages (as the repo README). Abstract-only landing pages that declare a same-host `citation_pdf_url` (USENIX, ACL Anthology, PMLR) are swapped for the PDF.
- A page that returns no paper text (empty, bot challenge, JavaScript-only shell) is rejected rather than stored.

Sites behind bot detection or a human-verification check, such as IEEE Xplore `/document/N` pages and OpenReview, can't be fetched automatically, and the researcher doesn't try to get past those checks. Pass the paper's DOI or arXiv ID instead, or open the page in your own browser and pass its text to `ingest_url_with_body`. For IEEE links, setting `fetcher.ieee.api_key` (an IEEE Xplore Metadata API key) lets the researcher look up the DOI from the article number itself.

Ask the running agent for compact evidence:

```text
paper_context(query="multi-agent code review", detail="brief")
concept_path(start="multi-agent review", end="code review")
project_landscape(project="developer", detail="brief")
```

## Private research content

Local file ingests default to `sensitivity="private"`; only trusted origins
may choose `"public"` for files that can be returned to external callers. Unmarked corpus entries
are private unless they came from a web or arXiv fetch. Blob-derived content
uses the blob's current Store sensitivity.

MCP, gateway, and unauthenticated callers search and filter public cards only.
Use `catalog_query` with `filters={"record_id": "…"}` for an exact private
identifier lookup; it returns an unranked, redacted card without the title
or text. A title, facet, or search term cannot discover a private card.
Corpus context and synthesis tools exclude private evidence before building
their responses. For untrusted callers they always note that some sources
may be withheld, regardless of the query or whether any private sources match.

## OCR for scanned records

Set `ocr.enabled: true` and add the directories containing scans to
`ocr.allowed_roots` (empty denies all local OCR paths). See `config.example.yaml`
for the model, DPI, per-request timeout, page limit, cache directory, and
native-text threshold. PDF ingest keeps native text where a page has at least
32 alphanumeric characters by default. Sparse pages and local images use OCR.
For a PDF whose pages are all below that threshold, the bus agent first
registers the original PDF in Store and then transcribes its first chunk
from Store. The ingest record includes `blob_id`, `document_id`, and
`version_id` in its metadata. OCR provenance is listed in
`metadata.ocr_pages`, including failed pages for a Store extraction.
Without Store wiring (standalone CLI or MCP), sparse pages still use the
local OCR path. Local PDFs outside `ocr.allowed_roots` get native
extraction only.

For local scanned PDFs, also allow the source directory in Store's
`blobs.allowed_roots`. `ingest_file` and `ingest_file_async` accept
`sensitivity="public"`; the default is `"private"`. For remote scans, Store
refetches the PDF URL (`blobs.url_fetch` must be enabled). If Researcher
used request credentials or cookies, it instead gives Store a temporary
copy under `ocr.staging_dir` (default
`/opt/khonliang/data/documents/researcher-staging`) and removes the copy
after registration. Allow that directory in Store and give the shared
service group read/traverse access (use a setgid directory if the services
have different default groups). Store must register the same SHA-256 of
the bytes Researcher read, or ingestion fails.

Call these skills on `researcher-primary`:

| Skill | Arguments | Returns |
| --- | --- | --- |
| `ocr_page` | Exactly one of `path`, `image_base64`, `blob_id`, or `document_id`. For a PDF, require 1-based `page_no`; omit it for an image. Optional `mode`. | Markdown `text`, page metadata, `confidence`, `low_confidence_words`, `low_word_rate`, `script_hint`, `needs_review`, optional `review_reason`, and `cached`. Store inputs also return `document_id`, `version_id`, and `section`. |
| `ocr_document` | Exactly one of `path` (PDF or directory of images), `blob_id`, or `document_id`. Optional `mode` and 1-based `start_page` (default `1`). | Page counts, `needs_review_pages`, `start_page`, inclusive `end_page`, `next_start_page` (`null` when done), and `truncated`. Paths return `sidecar_path`; Store inputs return `document_id`, `version_id`, and inline `pages` with a `section` handle on each page. |

For either skill, `blob_id` or `document_id` can be used with an optional
`version_id` to pin the source version. Use `document_id` to choose a
particular registration when multiple documents share the same raw bytes.
Researcher verifies the materialized file against Store's SHA-256 before
transcribing or reusing cached text. Returned `version_id` identifies the
OCR extraction, not necessarily the supplied source version. A `section`
handle contains `ordinal` and `body_hash` for that extraction version.
Store inputs do not write JSONL sidecars. Already published pages for the
same extractor version are reused without an Ollama call; subsequent
chunks add previously missing pages. A page-specific failure (for example,
an unreadable page or truncated OCR output) publishes an empty transcription
flagged for review and does not stop other pages in the chunk. A later call
retries that page. A repeat-limit failure retries the tile once with
`repeat_penalty: 1.1`. If the retry hits the repeat limit again or returns
truncated text, the page is flagged for review as above. Backend errors
and timeouts on either attempt fail the call without publishing
placeholders. For pages loaded from Store, `created_at` is the extraction
timestamp and `seconds` is `0` because no inference took place.

The extractor name is the configured model name without its tag. The
extractor version is `<model-tag>:<prompt-version>`, with `:table` or
`:formula` appended for those modes. Nondefault confidence thresholds
also produce a separate extraction version so cached review flags match
the requested settings.

Each call processes up to `ocr.max_pages` pages from `start_page`.
`start_page` must be within the input's page count. Image directories are
read in natural filename order, without recursing. Keep the input PDF or
directory unchanged between calls so page numbering stays stable.
For path inputs, the JSONL sidecar has one record per page in the chunk, with
the same text, confidence, and review fields as `ocr_page`. `needs_review`
applies to the **whole page**, not to an OCR crop. Both `page_no` and
`needs_review_pages` use absolute page numbers, not positions within the chunk.
The page cache key combines the SHA-256 of the image bytes (rendered PNG
bytes for PDFs), the exact Ollama model name/tag, `mode`, the
prompt/layout version, and any nondefault confidence thresholds. The sidecar
is keyed by the chunk's ordered page cache keys and starting page, so
repeated images at different positions keep the correct page numbers.
Repeats reuse the transcription without calling Ollama; moving a
file doesn't invalidate it. Clear `ocr.cache_dir` to discard local cached
text. Use a new model tag when replacing a model used for Store extractions;
clearing the local cache does not invalidate published pages. Large
document calls may need a longer bus request timeout.

To process a whole document, follow `next_start_page` rather than guessing
the chunk size:

```python
# The default bus request timeout (30 s) is far too short: each chunk makes
# one GPU call per page, each allowed up to ocr.timeout_s (180 s by default).
CHUNK_TIMEOUT_S = 20 * 180  # ocr.max_pages * ocr.timeout_s


async def ocr_sidecars(agent, path):
    start_page = 1
    while start_page is not None:
        reply = await agent.request(
            agent_type="researcher",
            operation="ocr_document",
            args={"path": path, "start_page": start_page},
            timeout=CHUNK_TIMEOUT_S,
        )
        chunk = reply["result"]
        if "error" in chunk:
            raise RuntimeError(chunk["error"])
        yield chunk["sidecar_path"]
        start_page = chunk["next_start_page"]
```

The [GLM-OCR task prompts](https://github.com/zai-org/GLM-OCR/blob/main/glmocr/config.yaml)
are `Text Recognition:` (`text`, default), `Table Recognition:` (`table`),
and `Formula Recognition:` (`formula`). The default uses the trained text
prompt at temperature zero. Since a full-page call can omit the heading, a
small first block set off by whitespace is read separately. A clear center
gutter yields left-column-then-right-column order. Tall regions split at
nearby whitespace, or into bands with 12.5% overlap when no gap is available;
exact shared lines at a seam are deduplicated. Explicit tables and formulas
keep their full width. Closely packed headings or complex layouts may still
require review or individual crops.

Each tile requests token log probabilities from Ollama. Page `confidence` is
the mean of `exp(logprob)` for returned non-whitespace tokens in the kept
text; it excludes outer model Markdown fences and deduplicated overlap, and
is `null` when no scores are available. If only some tiles have scores, only
those tokens contribute.
This is a model score, **not** an estimate of transcription accuracy:
confident substitutions and missing text can still require human review.

`low_confidence_words` lists the first 50 words whose lowest token
probability is below `ocr.word_confidence_threshold` (default
`0.60`). Entries contain `text`, minimum `prob`, and zero-based, end-exclusive
character offsets `start` and `end` in the assembled page text. `alternatives`
lists up to five candidate words made by substituting a token alternative
into the original word. Word and alternative previews are capped at 64
characters; offsets still cover the whole word.

`low_word_rate` divides the count of low-confidence words, including those
beyond the 50-item list, by all words on the page. A word here is a
whitespace-delimited span containing a letter or digit. Store does not
persist the rate; it is `null` when reusing a Store extraction or when
there are no words.

Pages require review if they have no text, their mean token confidence is
below `ocr.review_threshold` (default `0.975`), their `low_word_rate`
exceeds `ocr.low_word_rate_threshold` (default `0.03`), or their confidence
is `null` and `script_hint` is `handwritten`. Script geometry is
informational when a model score is available, and `indeterminate` does
not trigger review on its own.

These defaults come from a small, seven-page calibration. Blurry 1912
print scored `0.972` (39 low-confidence words out of about 950); clean
print scored `0.991`, `0.993`, and `0.995`. A typed 1898 deed scored
`0.990` (two low-confidence words), and a typed will scored `0.994`.
An 1854 handwritten deed scored `0.941` (33 low-confidence words out of
about 550). The earlier `0.85` threshold separated none of those cases.
Ingested text retains a note for flagged pages. Always compare critical
text against the scan, even when no flag appears.

OCR submits tiles to `http://127.0.0.1:8790/v1/submit` with the configured model
(default `glm-ocr:q8_0`). Remove any old `ocr.url` setting when upgrading.
For OCR and photo description, `dispatch.locality_acceptable` defaults to
`[gpu_local, cpu_local, gpu_remote]`. Use `[gpu_local, cpu_local]` to keep
execution on the dispatcher host. Only allow `gpu_remote` if all of the
dispatcher's remote GPU routes are trusted. The dispatcher must attest an
allowed locality in its reply; `cloud` and unknown values are rejected.
`ocr.max_submit_bytes` defaults to 1 MiB. OCR uses JPEG when a PNG tile
would exceed this budget after base64 encoding and room for the request
envelope. Only raise this value if the dispatcher accepts larger requests.
There is no cloud or direct Ollama fallback. Treat the local cache and
ingested text as sensitive. Base64 skill arguments travel through the bus;
prefer allowed local paths for private scans.

Run the live evaluation on tolltop-ai with the dispatcher active:

```sh
.venv/bin/python scripts/ocr_eval.py --config config.yaml
```

It generates synthetic pages, uses a fresh cache, and reports character error
rate (CER): printed and typed must each be below 3%; ledger and script are
report-only. Script pages use the bundled [Pacifico](https://github.com/googlefonts/Pacifico)
SIL Open Font License fixture; no system script font is needed. Use
`--script-font /path/to/cursive.ttf` to override it or `--show-text` for the
reference and transcription.

## Triage Store images

Use `classify_blob(blob_id, model?, force?)` to classify one Store image, or
`classify_blobs(blob_ids?, project?, collection?, model?, force?)` to classify a
batch sequentially. Provide blob IDs or a Store registration filter (`project`,
`collection`, or both). The batch returns per-blob results and `summary`
counts by content, orientation, typeface, recommended model and plan step.
Private blobs follow the same origin restrictions as photo description.

Triage classifies an EXIF-oriented thumbnail of at most 1024 px on its
longest side with local vision. Near-uniform images without connected ink are
labeled `blank` without a model call. `triage.model` defaults to `gemma4:12b`;
`qwen3.5:9b` is also supported, subject to `photo_description.local_models`.
The result includes these labels:

| Label | Values |
| --- | --- |
| `content` | `printed_text`, `handwritten_text`, `mixed_text`, `photograph`, `photo_mount_back`, `map_or_drawing`, `blank`, `other` |
| `orientation` | `0`, `90`, `180`, `270`: clockwise degrees needed to make the displayed image upright |
| `rotated_text_regions`, `margin_notes`, `tables_or_forms` | Booleans |
| `typeface` | `roman`, `fraktur`, `cursive_handwriting`, `none`, `mixed` |
| `text_density` | `none`, `sparse`, `dense` |
| `confidence` | `low`, `medium`, `high` |

The model reports which edge currently points up; `model_rotation` is its
clockwise correction before any probe. For sideways text, triage compares
OCR confidence and the amount of recognized text on two rotated center crops
when local OCR is enabled. For other sideways images it compares the two
rotated previews in both panel orders. `orientation_method` is `model` (no
probe), `probe_ocr`, or `probe_pairwise`. `orientation_scores` gives scores
keyed by correction on a 0–1 scale, or is empty when unavailable.
`needs_review` flags unclear orientation, missing or close evidence,
disagreement between panel orders, or a probe that changes `model_rotation`.
`aspect_ratio` is the EXIF-oriented width divided by height before correction.
Labels and aspect ratio are cached in Store by blob SHA, model, and
`recipe_version`; `cached` indicates a reuse and `force: true` refreshes the
cache. Plans are built from the current OCR and photo model settings.

The ordered `plan` starts with `rotate` (with `degrees`) if needed. Printed,
handwritten and mixed text, and photo mount backs get `ocr`; photo fronts and
mount backs get `describe_photo`. Blank images have an empty plan.
`models_needed` lists the distinct downstream models, not the triage model.
An OCR step with `marginalia: true` notes that regular text OCR already looks
for margin notes; it is not an OCR argument. Fraktur adds an OCR
recommendation with `fraktur: true` and marks the result `needs_review`, as
does low confidence. `rotated_region_ocr` is a recommendation only;
there is no handler for differently oriented text regions yet.

Pass the plan's `degrees` as `rotation` to `ocr_page`, `ocr_document`, or
`describe_photo` (do not rotate the source separately). Rotation is clockwise
after EXIF correction, before layout or cropping, and has a separate cache
entry. For `ocr_document` it applies to every page in the request. Omitting
`rotation` or using `0` preserves existing cache entries. Photo description
boxes refer to the corrected image.

## Describe historical photos

`researcher-primary` accepts `describe_photo(blob_id, prompt_profile?, model?)`
for a Store image. For sequential, resumable processing, use `describe_photos`
with exactly one of `blob_ids` (a list of Store IDs) or `collection` (the value
of the Store registration's `collection` metadata). A batch returns `results`
with each blob's status, artifact references or error.

The single-photo result has two representations:

- `prose` is a Markdown **string** suitable to display or print.
- `description` is an **object**, not a string. It contains `people_count`
  (integer or `null`), `approximate_ages` (age-band strings), `poses` (strings),
  `setting` (string or `null`), `objects` (strings), and `inferred: true`.

Other fields include `photo_format` (format and confidence), `era_estimate`
(year range, confidence and cues), `studio` (name, city, and street address
as transcribed, with `imprint_ocr` provenance and `needs_review` if any
supporting inscription needs review), and `inscriptions`.
Each inscription gives its kind, optional OCR `text`,
confidence, inferred/review flags, and a normalized `[left, top, right, bottom]`
box on a 0–1000 scale. If no text is legible, `text` is `null` and
`needs_review` is true. All descriptions are leads, not identities or facts;
check the source, especially when the overall `needs_review` flag is set.

The result also includes `blob_id`, `model`, `prompt_version`, `status`
(`created` or `skipped`), and linked Store `artifacts`. This preserves existing
OCR extractions. Vision and inscription OCR run locally; the model must be in
the `photo_description.local_models` allowlist. `photo_description.box_order`
sets the coordinate order requested from each model: `gemma4:12b` defaults to
`yxyx`; unlisted models use `xyxy`. The result always returns `xyxy` boxes.
Enable `ocr.enabled` to transcribe inscriptions.

## Repository Boundaries

- `khonliang-researcher`: application logic for ingestion, distillation, concept exploration, and researcher agent skills
- `khonliang-researcher-lib`: reusable research primitives shared by researcher and developer
- `khonliang-developer`: FR lifecycle, work bundles, specs, milestones, repo hygiene, git/GitHub automation
- `khonliang-bus` / `khonliang-bus-lib`: service registry, skill contracts, transport, and agent communication

When logic is useful outside this application, put it in `khonliang-researcher-lib`. When logic manages implementation work, put it in `khonliang-developer`.

## Validation

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m compileall researcher
```

The repo hygiene baseline is tracked in `docs/repo-hygiene-audit.md`.
