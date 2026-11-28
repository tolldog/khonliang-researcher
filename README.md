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

### Artifact backend

`artifacts.backend` defaults to `bus`, which keeps the existing skill routing
and read limits. Set it to `store` after the Store authority cutover and legacy
artifact import. This requires a `khonliang-bus-lib` with `StoreClient`.
`stage_payload`, `ingest_from_artifact`, and `distill_repo_docs` then use
`store-primary` without falling back to the legacy backend. Store failures
include an `error_code`, such as `unavailable`, `capacity`, or `not_found`.

Store issues the staged payload ID. Ingest accepts imported IDs unchanged,
holds the source until the idea pipeline finishes, and verifies the size and
SHA-256 of the full body before sending it to the pipeline. The staged artifact
is transient; the idea pipeline stores its own copy. The current hold API
requires explicit release: an interrupted request can leave an ingest hold
for operator reconciliation. A release failure after successful ingest reports
both the idea ID and the Store error.

In Store mode the repo-docs cache maps
`(producer, source_sha256, model, prompt_version)` to a live
`researcher_distillation` artifact using a metadata lookup. `repo_name` is
provenance, not a cache key. Imported `art_repodocs_<hex>` entries already
carry this metadata and remain readable under their original IDs. New entries
get Store-issued IDs; the create idempotency key identifies a publication
attempt, not the cache entry. After eviction a new attempt therefore gets a
fresh ID. Repo-docs cache entries are evictable and are not held.

Store mode also indexes fetched paper bodies (Markdown, or already-extracted
plain text) and records the document and version IDs on the knowledge entry.
Local paper bodies, distillation, and the existing `paper_context` details
(`compact`, `brief`, `full`) remain unchanged.

After deploying the document-capable Store and bus-lib, import pre-existing
papers without refetching their URLs:

```sh
khonliang-researcher --config config.yaml backfill-paper-documents
```

The command can be rerun; it skips linked entries and reuses the same paper
legacy IDs after an interruption. Keep `artifacts.paper_project` consistent
for ingestion and backfill (default `research`). CLI and standalone MCP use
`artifacts.bus_url` (default `http://localhost:8787`) to contact Store.

Use `paper_context(query="methods", detail="sections", entry_id="…")` for
ranked handles and snippets. Pass a hit's `version_id` and `heading_path` as
`path` with `query=""` and `detail="sections"` to read that section only.
Set `budget_chars` to bound the serialized reply; pass the returned cursor
with the same version and path to read the next page.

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

Ask the running agent for compact evidence:

```text
paper_context(query="multi-agent code review", detail="brief")
concept_path(start="multi-agent review", end="code review")
project_landscape(project="developer", detail="brief")
```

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
