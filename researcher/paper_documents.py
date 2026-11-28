"""Publish and read Store documents without replacing the local paper corpus."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import httpx

from khonliang.knowledge.store import KnowledgeEntry, KnowledgeStore, Tier
from researcher.fetcher import ContentFormat, _detect_format

if TYPE_CHECKING:
    from khonliang_bus.store_client import StoreClient


OWNER = "researcher-primary"
DEFAULT_PROJECT = "research"
_BUDGET_ERROR = '{"error":"budget"}'
MIN_SECTION_BUDGET = len(_BUDGET_ERROR)


class _StandaloneRequester:
    """Store requester for CLI and stdio, which have no registered BaseAgent."""

    def __init__(self, bus_url: str):
        self.url = f"{bus_url.rstrip('/')}/v1/request"

    async def request(self, *, agent_id, operation, args, timeout, response_mode):
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=timeout + 5.0)) as client:
            response = await client.post(self.url, json={
                "agent_id": agent_id, "operation": operation, "args": args,
                "timeout": timeout, "response_mode": response_mode,
            })
            return response.json()


def _json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

def render_section_response(payload: dict, budget_chars: int) -> str:
    rendered = _json(payload)
    return rendered if len(rendered.encode("utf-8")) <= budget_chars else _BUDGET_ERROR


def _legacy_media_type(metadata: dict) -> str:
    url = "" if metadata.get("source") == "url_with_body" else (
        metadata.get("fetched_url") or metadata["url"]
    )
    fmt = _detect_format(url, metadata.get("content_type") or "")
    return "text/markdown" if fmt == ContentFormat.MARKDOWN else "text/plain"


class PaperDocuments:
    def __init__(self, knowledge: KnowledgeStore, config: dict):
        self.knowledge = knowledge
        self.project = config.get("paper_project", DEFAULT_PROJECT)
        self.bus_url = config.get("bus_url", "http://localhost:8787")
        self.client: StoreClient | None = None

    def _store(self) -> StoreClient:
        if self.client is None:
            from khonliang_bus.store_client import StoreClient

            self.client = StoreClient(_StandaloneRequester(self.bus_url))
        return self.client

    async def _publish(self, entry_id: str, title: str, body: str, url: str, media_type: str) -> dict:
        from khonliang_bus.store_client import StoreUnavailable

        document = {
            "project": self.project, "owner": OWNER, "title": title,
            "media_type": media_type, "source_locator": url, "legacy_id": entry_id,
        }
        # The legacy ID binds the logical document; the attempt key also pins
        # the exact raw body and metadata across an interrupted migration.
        raw_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
        key = hashlib.sha256(f"researcher_paper:{_json(document)}:{raw_hash}".encode()).hexdigest()
        result = await self._store().artifact_create(
            kind="researcher_paper", title=title, content=body, producer=OWNER,
            content_type=media_type, document=document, idempotency_key=key,
        )
        refs = {name: result.get(name) for name in ("document_id", "version_id")}
        if not all(isinstance(ref, str) and ref for ref in refs.values()):
            raise StoreUnavailable("Store did not confirm the paper's document and version IDs")
        return refs

    async def publish_entry(self, entry: KnowledgeEntry, media_type: str) -> None:
        entry.metadata.update(await self._publish(
            entry.id, entry.title, entry.content, entry.metadata["url"], media_type,
        ))

    async def backfill(self) -> int:
        """Import existing paper bodies, preserving all non-document columns and metadata."""
        from khonliang_bus.store_client import StoreError

        imported = 0
        after = ""
        while True:
            # Close the read transaction before awaiting Store. Keyset paging
            # bounds memory without putting a corpus scan on the network path.
            with closing(sqlite3.connect(self.knowledge.db_path)) as conn:
                rows = conn.execute(
                    """
                    SELECT id, title, content, metadata FROM knowledge
                    WHERE id > ? AND tier = ?
                      AND EXISTS (SELECT 1 FROM json_each(tags) WHERE value = 'paper')
                      AND coalesce(trim(json_extract(metadata, '$.url')), '') <> ''
                      AND (coalesce(json_extract(metadata, '$.document_id'), '') = ''
                           OR coalesce(json_extract(metadata, '$.version_id'), '') = '')
                    ORDER BY id LIMIT 16
                    """,
                    (after, Tier.IMPORTED.value),
                ).fetchall()
            if not rows:
                return imported
            for entry_id, title, body, encoded_metadata in rows:
                after = entry_id
                if not body.strip():
                    continue
                metadata = json.loads(encoded_metadata)
                try:
                    refs = await self._publish(
                        entry_id, title, body, metadata["url"], _legacy_media_type(metadata),
                    )
                except StoreError as exc:
                    raise RuntimeError(f"Paper {entry_id}: {exc.code}: {exc}") from exc
                with closing(sqlite3.connect(self.knowledge.db_path)) as conn, conn:
                    updated = conn.execute(
                        """UPDATE knowledge SET metadata = json_patch(coalesce(metadata, '{}'), ?)
                           WHERE id = ? AND content = ? AND title = ?
                             AND json_extract(metadata, '$.url') = ?""",
                        (_json(refs), entry_id, body, title, metadata["url"]),
                    ).rowcount
                if not updated:
                    raise RuntimeError(f"Paper {entry_id} changed during backfill; rerun the command")
                imported += 1

    async def context(
        self, query: str, *, entry_id: str, document_id: str, version_id: str,
        path: list[dict[str, Any]] | None, body_hash: str, cursor: str,
        limit: int, budget_chars: int,
    ) -> str:
        from khonliang_bus.store_client import StoreError

        section_read = path is not None or bool(body_hash)
        if (entry_id and (document_id or version_id)) or (document_id and version_id):
            return render_section_response({"error": "invalid"}, budget_chars)
        if entry_id:
            # Only fetch locators, never the local whole-paper body.
            with closing(sqlite3.connect(self.knowledge.db_path)) as conn:
                refs = conn.execute(
                    """SELECT json_extract(metadata, '$.document_id'), json_extract(metadata, '$.version_id')
                       FROM knowledge WHERE id = ? AND tier = ?
                         AND EXISTS (SELECT 1 FROM json_each(tags) WHERE value = 'paper')""",
                    (entry_id, Tier.IMPORTED.value),
                ).fetchone()
            if not refs or not all(refs):
                return render_section_response({"error": "not_found"}, budget_chars)
            if section_read:
                version_id = refs[1]
            else:
                document_id = refs[0]

        try:
            if section_read and (version_id or document_id):
                target = {"version_id": version_id} if version_id else {"document_id": document_id}
                from khonliang_bus.docindex import HeadingSegment

                try:
                    heading_path = None if path is None else tuple(HeadingSegment(**segment) for segment in path)
                except TypeError:
                    return render_section_response({"error": "invalid"}, budget_chars)
                result = await self._store().artifact_excerpt(
                    mode="section", **target, project=self.project, path=heading_path, body_hash=body_hash or None,
                    cursor=cursor or None, budget_chars=budget_chars,
                )
            elif document_id and query.strip() and not cursor:
                result = await self._store().artifact_grep(
                    mode="indexed", query=query, document_id=document_id, project=self.project,
                    limit=limit, budget_chars=budget_chars,
                )
            else:
                return render_section_response({"error": "invalid"}, budget_chars)
        except StoreError as exc:
            return render_section_response({"error": exc.code}, budget_chars)
        return render_section_response(asdict(result), budget_chars)
