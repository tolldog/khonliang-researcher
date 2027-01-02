"""Read views that keep private corpus entries out of MCP tools and prompts."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from contextvars import ContextVar
from copy import copy
from functools import wraps
from inspect import isawaitable
from itertools import islice

from khonliang.knowledge.store import KnowledgeStore, Tier
from khonliang.knowledge.triples import Triple
from khonliang_bus.context import origin_is_trusted

from researcher.ocr import OCRError
from researcher.self_catalog import entry_sensitivity_facets


_PUBLIC_BLOBS_TTL = 60
_MAX_TRIPLES = 5000
_MAX_SEARCH_HITS = 500
_WITHHELD_NOTE = "Some sources may be withheld."


class _Scoped:
    def __init__(self, original, current: ContextVar, attribute: str | None = None):
        self._original = original
        self._current = current
        self._attribute = attribute

    def __getattr__(self, key):
        active = self._current.get()
        if active is None:
            if self._attribute == "knowledge" and key == "get_axioms_text" and not origin_is_trusted():
                return _KnowledgeView(self._original, set()).get_axioms_text
            if self._attribute == "knowledge" and key == "add":
                return self._add_caller_knowledge
            target = self._original
        else:
            target = getattr(active, self._attribute) if self._attribute else active
        return getattr(target, key)

    def _add_caller_knowledge(self, entry):
        if entry.source == "mcp":
            if self._original.get(entry.id) is not None:
                raise ValueError("entry identifier already exists")
            entry.metadata["sensitivity"] = "public"
        return self._original.add(entry)


def _blob_ids(db_path: str) -> list[str]:
    with closing(sqlite3.connect(db_path)) as conn:
        return [row[0] for row in conn.execute("""
            SELECT DISTINCT coalesce(json_extract(metadata, '$.source_blob'), json_extract(metadata, '$.blob_id')) AS blob
            FROM knowledge WHERE typeof(blob) = 'text' AND blob != ''
        """)]


class _KnowledgeView:
    def __init__(self, store, public_blobs: set[str]):
        self._store = store
        self.db_path = getattr(store, "db_path", None)
        self._public_blobs = public_blobs

    def _public(self, entry):
        facets = entry_sensitivity_facets(entry)
        blob_id = facets.get("source_blob")
        if blob_id:
            allowed = blob_id in self._public_blobs
        elif entry.metadata.get("parent_id") and "sensitivity" not in entry.metadata:
            parent = self._store.get(entry.metadata["parent_id"])
            # Summary provenance points at a source entry, never at another summary.
            parent_facets = entry_sensitivity_facets(parent) if parent is not None else {}
            parent_blob = parent_facets.get("source_blob")
            allowed = (parent_blob in self._public_blobs if parent_blob else
                       parent_facets.get("sensitivity") == "public")
        else:
            allowed = facets["sensitivity"] == "public"
        return allowed

    def get(self, entry_id, *, content=True):
        value = self._store.get(entry_id, content=content)
        return value if value is not None and self._public(value) else None

    def search(self, query, scope=None, tier=None, limit=10):
        if limit == 0:
            return []
        words = [
            word for token in query.split() for word in re.split(r"[^\w-]+", token)
            # Like the core search, split paths and punctuation. Keep the
            # one-character FTS token for language names written C++ or C#.
            if len(word) > 1 or (word.casefold() == "c" and token.casefold() in ("c++", "c#"))
        ]
        if not words:
            return []
        terms = " OR ".join(f'"{word}"' for word in words)
        clauses = ["knowledge_fts MATCH ?", "public_entry(k.metadata, k.source, p.metadata, p.source)"]
        params = [terms]
        if tier is None:
            clauses.append("k.tier > 1")
        else:
            clauses.append("k.tier = ?")
            params.append(tier.value)
        if scope is not None:
            clauses.append("(k.scope = ? OR k.scope = 'global')")
            params.append(scope)
        params.append(min(limit, _MAX_SEARCH_HITS) if limit > 0 else _MAX_SEARCH_HITS)
        with closing(self._store._conn()) as conn:
            conn.create_function("public_entry", 4, self._public_metadata, deterministic=True)
            rows = conn.execute(f"""
                SELECT k.* FROM knowledge_fts f JOIN knowledge k ON k.rowid = f.rowid
                LEFT JOIN knowledge p ON p.id = json_extract(k.metadata, '$.parent_id')
                WHERE {' AND '.join(clauses)}
                ORDER BY k.updated_at DESC, k.id LIMIT ?
            """, params)
            return [self._store._row_to_entry(row) for row in rows]

    def _public_metadata(self, metadata, source, parent_metadata, parent_source):
        meta = json.loads(metadata or "{}")
        if "sensitivity" not in meta and not (meta.get("source_blob") or meta.get("blob_id")) and meta.get("parent_id"):
            if parent_metadata is None:
                return False
            meta, source = json.loads(parent_metadata), parent_source
        blob_id = meta.get("source_blob") or meta.get("blob_id")
        if blob_id:
            return blob_id in self._public_blobs
        source = source or meta.get("url") or ""
        return meta.get("sensitivity", "public" if source.startswith(("https://", "http://", "arxiv:")) else "private") == "public"

    def get_by_tier(self, tier):
        return [entry for entry in self._store.get_by_tier(tier) if self._public(entry)]

    def get_by_status(self, status, tier=None):
        return [entry for entry in self._store.get_by_status(status, tier=tier) if self._public(entry)]

    def get_by_scope(self, scope, tier=None):
        return [entry for entry in self._store.get_by_scope(scope, tier=tier) if self._public(entry)]

    def get_axioms(self):
        return self.get_by_tier(Tier.AXIOM)

    get_axioms_text = KnowledgeStore.get_axioms_text
    build_context = KnowledgeStore.build_context

    def add(self, entry):
        return self._store.add(entry)

    def set_status(self, entry_id, status):
        return self._store.set_status(entry_id, status)

    def remove(self, entry_id):
        return self._store.remove(entry_id)


class _TripleView:
    def __init__(self, store, knowledge: _KnowledgeView):
        self._store = store
        self.db_path = getattr(store, "db_path", None)
        self._knowledge = knowledge

    def _select(self, clauses, params, min_confidence, limit):
        cap = _MAX_TRIPLES if limit is None or limit < 0 else min(limit, _MAX_TRIPLES)
        if cap == 0:
            return []
        with closing(self._store._conn()) as conn:
            conn.create_function("public_entry", 4, self._knowledge._public_metadata, deterministic=True)
            rows = conn.execute(f"""
                SELECT t.subject, t.predicate, t.object, t.created_at, t.updated_at, t.access_count,
                       max(s.confidence) AS confidence, json_group_object(s.source, s.confidence) AS sources
                FROM triples t JOIN triple_sources s ON s.triple_id = t.id
                JOIN knowledge k ON k.id = substr(s.source, instr(s.source, ':') + 1)
                LEFT JOIN knowledge p ON p.id = json_extract(k.metadata, '$.parent_id')
                WHERE public_entry(k.metadata, k.source, p.metadata, p.source)
                      AND substr(s.source, 1, instr(s.source, ':')) IN ('paper:', 'idea:')
                      {' AND ' + ' AND '.join(clauses) if clauses else ''}
                GROUP BY t.id HAVING max(s.confidence) >= ?
                ORDER BY confidence DESC, t.id LIMIT ?
            """, (*params, min_confidence, cap))
            result = []
            for row in rows:
                fields = dict(row)
                sources = json.loads(fields.pop("sources"))
                result.append(Triple(**fields, source="\n".join(sources), source_confidences=sources))
            return result

    def get(self, subject=None, predicate=None, obj=None, min_confidence=0.0, limit=None):
        fields = (("t.subject", subject), ("t.predicate", self._store._normalize_predicate(predicate) if predicate else None),
                  ("t.object", obj))
        clauses, params = [], []
        for column, value in fields:
            if value:
                clauses.append(f"{column} = ?")
                params.append(value)
        return self._select(clauses, params, min_confidence, limit)

    def search(self, query, limit=20):
        return self._select(["(t.subject LIKE ? OR t.predicate LIKE ? OR t.object LIKE ?)"], [f"%{query}%"] * 3, 0, limit)

    def build_context(self, subjects=None, predicates=None, max_triples=20, min_confidence=0.3):
        eligible = (triple for triple in self.get(min_confidence=min_confidence)
                    if (triple.subject in subjects if subjects else not predicates or triple.predicate in predicates)
                    and triple.confidence >= min_confidence)
        return "\n".join(f"{t.subject} {t.predicate} {t.object} ({t.confidence:.0%})"
                         for t in islice(eligible, max(0, max_triples)))

    def add(self, *args, **kwargs):
        return self._store.add(*args, **kwargs)

    def remove_source(self, *args, **kwargs):
        return self._store.remove_source(*args, **kwargs)


class _PassageView:
    """Passages of visible entries only: a passage is as private as its entry."""

    def __init__(self, store, knowledge: _KnowledgeView):
        self._store = store
        self._knowledge = knowledge

    def __getattr__(self, key):
        # Writes (sync, remove) pass through; every read is defined below.
        return getattr(self._store, key)

    def _visible(self, entry_id):
        return self._knowledge.get(entry_id, content=False) is not None

    def get_passage(self, passage_id):
        passage = self._store.get_passage(passage_id)
        return passage if passage is not None and self._visible(passage.entry_id) else None

    def get_passages(self, entry_id, *args, **kwargs):
        return self._store.get_passages(entry_id, *args, **kwargs) if self._visible(entry_id) else []

    def search_passages(self, query, limit=10, *, entry_id=None):
        if limit <= 0:
            return []
        hits = self._store.search_passages(query, limit=_MAX_SEARCH_HITS, entry_id=entry_id)
        visible = {}
        return [
            p for p in hits
            if visible.setdefault(p.entry_id, self._visible(p.entry_id))
        ][:limit]

    def near_duplicates(self, passage_id, *args, **kwargs):
        if self.get_passage(passage_id) is None:
            return []
        return [(p, d) for p, d in self._store.near_duplicates(passage_id, *args, **kwargs)
                if self._visible(p.entry_id)]


class _TriplePassageView:
    def __init__(self, store, passages: _PassageView):
        self._store = store
        self._passages = passages

    def __getattr__(self, key):
        return getattr(self._store, key)

    def passages_for(self, concept, limit):
        return [(e, p) for e, p in self._store.passages_for(concept, _MAX_TRIPLES)
                if self._passages._visible(e)][:limit]


class _DigestView:
    def __init__(self, store, knowledge: _KnowledgeView):
        self._store = store
        self._knowledge = knowledge

    def get_since(self, **kwargs):
        rows = []
        for event in self._store.get_since(**kwargs):
            metadata = event.metadata or {}
            entry_id = metadata.get("entry_id") or metadata.get("idea_id")
            if entry_id and self._knowledge.get(entry_id):
                rows.append(event)
        return rows

    def record(self, **kwargs):
        return self._store.record(**kwargs)


class CorpusVisibility:
    def __init__(self, pipeline):
        self._original = pipeline
        self._view = ContextVar("researcher_public_corpus", default=None)
        self.pipeline = _Scoped(pipeline, self._view)
        self.knowledge = _Scoped(pipeline.knowledge, self._view, "knowledge")
        self.triples = _Scoped(pipeline.triples, self._view, "triples")
        self._blob_lock = asyncio.Lock()
        self._blob_cache: set[str] = set()
        self._blob_expires = 0.0

    async def _public_blobs(self) -> set[str]:
        if time.monotonic() < self._blob_expires:
            return self._blob_cache
        async with self._blob_lock:
            if time.monotonic() >= self._blob_expires:
                self._blob_cache = await self._load_public_blobs()
                self._blob_expires = time.monotonic() + _PUBLIC_BLOBS_TTL
            return self._blob_cache

    async def _load_public_blobs(self) -> set[str]:
        pipeline = self._original
        store = getattr(pipeline, "_origin_store", None)
        if store is None:
            return set()
        ids = await asyncio.to_thread(_blob_ids, pipeline.knowledge.db_path)

        async def public(blob_id):
            try:
                blob = await store.call("blob_metadata", {"blob_id": blob_id})
            except OCRError:
                return None
            return blob_id if blob.get("sensitivity") == "public" else None

        visible = set()
        for start in range(0, len(ids), 8):
            visible.update(blob for blob in await asyncio.gather(*(public(b) for b in ids[start:start + 8])) if blob)
        return visible

    def wrap(self, fn: Callable):
        @wraps(fn)
        async def scoped(*args, **kwargs):
            if origin_is_trusted():
                result = fn(*args, **kwargs)
                return await result if isawaitable(result) else result

            pipeline = copy(self._original)
            pipeline.knowledge = _KnowledgeView(pipeline.knowledge, await self._public_blobs())
            pipeline.triples = _TripleView(pipeline.triples, pipeline.knowledge)
            pipeline.digest = _DigestView(pipeline.digest, pipeline.knowledge)
            if getattr(pipeline, "passages", None) is not None:
                pipeline.passages = _PassageView(pipeline.passages, pipeline.knowledge)
            if getattr(pipeline, "triple_passages", None) is not None:
                pipeline.triple_passages = _TriplePassageView(
                    pipeline.triple_passages, pipeline.passages
                )
            token = self._view.set(pipeline)
            try:
                result = fn(*args, **kwargs)
                if isawaitable(result):
                    result = await result
            finally:
                self._view.reset(token)
            if isinstance(result, str) and result.startswith("{"):
                try:
                    payload = json.loads(result)
                except ValueError:
                    pass
                else:
                    payload["source_visibility_note"] = _WITHHELD_NOTE
                    return json.dumps(payload)
            return f"{result}\n\n{_WITHHELD_NOTE}"

        return scoped
