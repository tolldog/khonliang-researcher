"""Replicate Store OCR/description index cards into the federated SelfCatalog."""

from __future__ import annotations

import asyncio
import base64
import logging
import math
import struct

import aiohttp
from khonliang_bus.context import origin_is_trusted

from researcher.model_locality import is_cloud_alias, trusted_model_names
from researcher.ocr import OCRStore, _ollama_slot
from researcher.self_catalog import IndexRecord

logger = logging.getLogger(__name__)

KINDS = ("ocr_page", "photo_description")
EMBED_URL = "http://127.0.0.1:11434/api/embed"
TEXT_LIMIT = 4000
EMBED_MODEL = "nomic-embed-text"


class BlobIndexError(RuntimeError):
    pass


async def _embed(model: str, dimensions: int | None, texts: list[str], *, priority: bool = False) -> list[bytes]:
    # /v1/submit does not expose dispatcher embed_input. Its Ollama shim
    # supports embedding, but cannot enforce per-request locality. Use the
    # actual loopback Ollama endpoint, sharing the in-process OCR/vision slot.
    timeout = aiohttp.ClientTimeout(total=60)
    try:
        async with _ollama_slot(priority=priority), aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(EMBED_URL, json={"model": model, "input": texts, "truncate": True},
                                    allow_redirects=False) as response:
                if response.status != 200:
                    raise BlobIndexError(f"Local embedding backend returned HTTP {response.status}")
                result = await response.json()
    except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
        raise BlobIndexError(f"Local embedding backend failed ({type(exc).__name__})") from None
    vectors = result.get("embeddings") if isinstance(result, dict) else None
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        raise BlobIndexError("Local embedding backend returned the wrong vector count")
    packed = []
    size = dimensions
    for vector in vectors:
        if not isinstance(vector, list) or not vector or any(type(x) not in (int, float) or not math.isfinite(x)
                                                            for x in vector):
            raise BlobIndexError("Local embedding backend returned an invalid vector")
        size = size or len(vector)
        if len(vector) != size:
            raise BlobIndexError("Local embedding dimensions do not match the catalog spec")
        try:
            packed.append(struct.pack(f"<{size}f", *vector))
        except OverflowError:
            raise BlobIndexError("Local embedding backend returned an out-of-range vector") from None
    return packed


class BlobCatalog:
    def __init__(self, catalog, request, config: dict):
        self.catalog = catalog
        self.request = request
        self.store = OCRStore(request)
        projects = config.get("projects")
        if not isinstance(projects, list) or not projects or any(
            not isinstance(project, str) or not project.strip() for project in projects
        ):
            raise ValueError("blob_catalog.projects must list at least one nonempty Store project")
        self.projects = tuple(dict.fromkeys(projects))
        self.poll_seconds = config.get("poll_seconds", 300)
        self.page_size = config.get("page_size", 20)
        self.embedding_batch_size = config.get("embedding_batch_size", 4)
        self.local_models = trusted_model_names(config.get("local_models"), (EMBED_MODEL, f"{EMBED_MODEL}:latest"))
        if not 1 <= self.page_size <= 100 or not 1 <= self.embedding_batch_size <= 16 or self.poll_seconds < 1:
            raise ValueError("blob_catalog page size, embedding batch size or poll interval is out of range")
        self._sync_lock = asyncio.Lock()
        self._spec_lock = asyncio.Lock()
        self._spec_attempted = False
        self._marked_spec_version = None
        self._marked_projects: set[str] = set()

    async def _mark_projects(self, spec, projects) -> bool:
        version = spec["version"] if isinstance(spec, dict) else spec.version
        if version != self._marked_spec_version:
            self._marked_projects.clear()
            self._marked_spec_version = version
        unseen = set(projects) - self._marked_projects
        for project in unseen:
            await asyncio.to_thread(self.catalog.mark_stale_for_spec_bump, project, spec)
            self._marked_projects.add(project)
        return bool(unseen)

    def _pending_projects(self) -> set[str]:
        # The shared catalog exposes a row backlog rather than a project
        # projection. Enumerate it only when applying a different spec.
        return {row["project"] for row in self.catalog.pending_embeddings(limit=-1)}

    async def _refresh_spec(self, *, first_only: bool = False) -> None:
        async with self._spec_lock:
            if first_only and self._spec_attempted:
                return
            self._spec_attempted = True
            try:
                envelope = await self.request(agent_type="librarian", operation="get_catalog_spec", args={}, timeout=15)
                spec = envelope.get("result", envelope)
                if not isinstance(spec, dict) or type(spec.get("version")) is not int:
                    raise BlobIndexError("Librarian did not provide a catalog spec")
                if spec["version"] >= self.catalog.spec.version:
                    projects = set(self.projects)
                    if spec["version"] != self._marked_spec_version:
                        projects.update(await asyncio.to_thread(self._pending_projects))
                    await self._mark_projects(spec, projects)
            except Exception as exc:
                # Keep serving with the last applied spec (or the bootstrap spec).
                logger.warning("Blob catalog spec refresh failed; using cached spec (%s)", type(exc).__name__)

    def _embedding_settings(self) -> tuple[str, int | None]:
        spec = self.catalog.spec
        model = spec.embedding_model or EMBED_MODEL
        # Some Ollama model identifiers can offload to cloud even when the
        # HTTP endpoint is loopback. Only the installed local model is allowed.
        if is_cloud_alias(model) or model not in self.local_models:
            raise BlobIndexError("Catalog embedding model is not in the trusted local embedding allowlist")
        return model, spec.embedding_dims

    @staticmethod
    def _embedding_text(model: str, text: str, *, query: bool = False) -> str:
        if model.split(":", 1)[0] != EMBED_MODEL:
            return text
        return ("search_query: " if query else "search_document: ") + text

    async def query_vector(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip() or len(text) > TEXT_LIMIT:
            raise ValueError(f"query_text must be 1–{TEXT_LIMIT} characters")
        await self._refresh_spec(first_only=True)
        model, dims = self._embedding_settings()
        vector, = await _embed(model, dims, [self._embedding_text(model, text, query=True)], priority=True)
        return {"query_vector": base64.b64encode(vector).decode("ascii"), "model": model, "dimensions": len(vector) // 4}

    async def fill_embeddings(self) -> int:
        # The first encoding operation, query or document, must use the same
        # spec. A regular worker cycle has already initialized/refreshed it.
        await self._refresh_spec(first_only=True)
        # Mark every project reached by the shared pending queue, even if it
        # isn't configured for blob mirroring. Reread tokens after invalidation.
        async with self._spec_lock:
            while True:
                rows = await asyncio.to_thread(self.catalog.pending_embeddings, self.embedding_batch_size)
                if not rows:
                    return 0
                if not await self._mark_projects(self.catalog.spec, (row["project"] for row in rows)):
                    break
            model, dims = self._embedding_settings()
        vectors = await _embed(model, dims, [self._embedding_text(model, row["text"]) for row in rows])
        if (model, dims) != self._embedding_settings():
            return 0
        committed = 0
        for row, vector in zip(rows, vectors, strict=True):
            committed += await asyncio.to_thread(
                self.catalog.store_embedding, row["project"], row["record_id"], vector, model,
                expected_updated_at=row["updated_at"], expected_embedding_token=row["embedding_token"],
            )
        return committed

    async def _upsert(self, project: str, kind: str, record_id: str, text: str, facets: dict) -> None:
        await asyncio.to_thread(self.catalog.upsert, IndexRecord(
            project=project, source=self.catalog.source, record_id=record_id, schema_version=1,
            kind=kind, text=text, facets=facets,
            ref={"skill": "blob_catalog_citation", "args": {"project": project, "record_id": record_id}},
        ))

    async def _ocr_cards(self, project: str, blob_id: str, registration: dict, extraction: dict,
                         base: dict) -> set[str]:
        pinned = {"project": project, "document_id": extraction["document_id"],
                  "version_id": extraction["version_id"], "budget_chars": 12000}
        args = {**pinned, "mode": "outline"}
        records = set()
        while True:
            outline = await self.store.call("artifact_excerpt", args)
            for section in outline["sections"]:
                heading = section["heading"]
                if not heading or not heading.startswith("Page ") or not section["body_bytes"]:
                    continue
                page_text = heading.removeprefix("Page ")
                if not page_text.isdecimal():
                    continue
                page = int(page_text)
                record_id = f"ocr:{blob_id}:{page}"
                facets = {**base, "title": registration["title"], "document_id": pinned["document_id"],
                          "version_id": pinned["version_id"], "page": page, "body_hash": section["body_hash"],
                          "path": section["heading_path"], "model": extraction["model"]}
                old = await asyncio.to_thread(self.catalog.get, project, record_id)
                if old and old.facets == facets:
                    records.add(record_id)
                    continue
                if old and old.facets.get("body_hash") == facets["body_hash"]:
                    text = old.text
                else:
                    body = await self.store.call("artifact_excerpt", {
                        **pinned, "mode": "section", "path": section["heading_path"], "body_hash": section["body_hash"],
                    })
                    text = body["body"].strip()[:TEXT_LIMIT]
                if text:
                    await self._upsert(project, "ocr_page", record_id, text, facets)
                    records.add(record_id)
            if not outline.get("cursor"):
                return records
            args["cursor"] = outline["cursor"]

    async def _photo_card(self, project: str, photo: dict, base: dict) -> str | None:
        record_id = f"photo:{photo['document_id']}"
        facets = {**base, "inferred": True,
                  **{key: photo[key] for key in ("document_id", "version_id", "artifact_id", "model")}}
        old = await asyncio.to_thread(self.catalog.get, project, record_id)
        if old and old.facets == facets:
            return record_id
        source = await self.store.call("artifact_get", {"id": facets["artifact_id"], "max_chars": TEXT_LIMIT})
        text = source["text"].partition("\n\n## Structured leads\n")[0].strip()
        if not text:
            return None
        await self._upsert(project, "photo_description", record_id, text, facets)
        return record_id

    async def _index_blob(self, project: str, blob_id: str) -> set[str]:
        blob = await self.store.call("blob_metadata", {"blob_id": blob_id}, missing_ok=True)
        if not blob:
            return set()
        derived = blob.get("derived")
        if not isinstance(derived, list):
            raise BlobIndexError("Store did not return its derived-document inventory")
        registrations = {r["document_id"]: r for r in blob["registrations"] if r["project"] == project}
        if not registrations:
            return set()
        base = {"source_blob": blob_id, "sensitivity": blob["sensitivity"]}
        records = set()
        # The inventory orders current selections newest first. Index one OCR
        # recipe per source blob/project to avoid duplicate sibling pages.
        for extraction in blob["extractions"]:
            registration = registrations.get(extraction["document_id"])
            if registration is not None:
                records.update(await self._ocr_cards(project, blob_id, registration, extraction, base))
                break
        for photo in derived:
            if photo["kind"] != "photo_description":
                continue
            if not {"project", "version_id", "artifact_id"} <= photo.keys():
                raise BlobIndexError("Store derived photo inventory requires project, version_id and artifact_id (64f01f4)")
            if photo["project"] == project:
                record = await self._photo_card(project, photo, base)
                if record:
                    records.add(record)
        return records

    async def _try_index_blob(self, project: str, blob_id: str, keep: set[str], failed: set[str]) -> None:
        try:
            keep.update(await self._index_blob(project, blob_id))
        except Exception as exc:
            # One unavailable or malformed blob cannot stop the inventory,
            # and a partial refresh is not authority to prune its old cards.
            failed.add(blob_id)
            logger.warning("Blob catalog skipped a failed blob (%s)", type(exc).__name__)

    async def _prune(self, project: str, keep: set[str], blob_id: str | None = None, *,
                     seen: set[str] | None = None, failed: set[str] | None = None) -> int:
        removed = 0
        if seen is None:
            seen = set()
        if failed is None:
            failed = set()
        for kind in KINDS:
            filters = {"kind": kind}
            if blob_id is not None:
                filters["source_blob"] = blob_id
            existing = await asyncio.to_thread(self.catalog.query, project, filters=filters,
                                               fields=["record_id", "facets"], limit=-1)
            for row in existing["rows"]:
                record = row["record_id"]
                if record in keep:
                    continue
                source = row["facets"]["source_blob"]
                if blob_id is None and source not in seen:
                    # Store pagination is not a snapshot; a concurrent link
                    # or unlink can shift a still-live blob past our cursor.
                    seen.add(source)
                    await self._try_index_blob(project, source, keep, failed)
                if source not in failed and record not in keep:
                    removed += await asyncio.to_thread(self.catalog.delete, project, record)
        return removed

    async def refresh_blob(self, project: str, blob_id: str) -> dict:
        if project not in self.projects:
            raise ValueError("project is not enabled for blob catalog indexing")
        if not isinstance(blob_id, str) or not blob_id.strip():
            raise ValueError("blob_id is required")
        async with self._sync_lock:
            records = await self._index_blob(project, blob_id)
            removed = await self._prune(project, records, blob_id)
        return {"indexed": len(records), "removed": removed}

    async def sweep_project(self, project: str) -> None:
        args = {"project": project, "limit": self.page_size}
        seen, records, failed = set(), set(), set()
        async with self._sync_lock:
            while True:
                page = await self.store.call("blob_search", args)
                for hit in page["hits"]:
                    blob_id = hit["blob_id"]
                    if blob_id not in seen:
                        seen.add(blob_id)
                        await self._try_index_blob(project, blob_id, records, failed)
                if not page["truncated"]:
                    break
                args["cursor"] = page["next_cursor"]
            # Only prune after a complete inventory; a failed scan can't drop cards.
            await self._prune(project, records, seen=seen, failed=failed)

    async def citation(self, project: str, record_id: str) -> dict:
        if project not in self.projects or not isinstance(record_id, str) or not record_id:
            raise ValueError("a configured project and record_id are required")
        record = await asyncio.to_thread(self.catalog.get, project, record_id)
        if record is None or record.kind not in KINDS:
            raise BlobIndexError("Blob catalog record not found")
        facets = record.facets
        blob_id = facets["source_blob"]
        selector = {"blob_id": blob_id}
        blob = await self.store.blob_metadata(selector)
        if "error" in blob:
            return {"error": blob["error"]}
        if not any(reg["project"] == project for reg in blob["registrations"]):
            raise BlobIndexError("Source blob is no longer registered in this project")
        if not origin_is_trusted() and blob.get("sensitivity") != "public":
            ids = {key: facets[key] for key in ("document_id", "version_id", "artifact_id", "page") if key in facets}
            return {"record_id": record_id, "blob_id": blob_id, "kind": record.kind, **ids,
                    "excerpt": None, "url": None, "sensitivity": "private", "redacted": "private"}
        location = await self.store.locate(selector, field="url")
        if "error" in location:
            return {"error": location["error"]}
        if record.kind == "ocr_page":
            source = await self.store.call("artifact_excerpt", {
                "mode": "section", "project": project, **{key: facets[key] for key in (
                    "document_id", "version_id", "path", "body_hash",
                )},
            })
            evidence = {"handle": source["handle"], "page": facets["page"], "excerpt": source["body"]}
        else:
            source = await self.store.call("artifact_get", {"id": facets["artifact_id"], "max_chars": TEXT_LIMIT})
            evidence = {"document_id": facets["document_id"], "version_id": facets["version_id"],
                        "artifact_id": facets["artifact_id"], "excerpt": source["text"]}
        return {"blob_id": blob_id, "url": location["url"], **evidence}

    async def _run_cycle(self) -> None:
        await self._refresh_spec()
        for project in self.projects:
            try:
                await self.sweep_project(project)
            except Exception as exc:
                # Isolate projects and never put private Store text in logs.
                logger.warning("Blob catalog inventory failed (%s)", type(exc).__name__)
        try:
            while await self.fill_embeddings():
                await asyncio.sleep(0)
        except Exception as exc:
            logger.warning("Blob catalog embeddings failed (%s)", type(exc).__name__)

    async def run(self) -> None:
        while True:
            try:
                await self._run_cycle()
            except Exception as exc:
                logger.error("Blob catalog cycle failed (%s); retrying after poll interval", type(exc).__name__)
            await asyncio.sleep(self.poll_seconds)
