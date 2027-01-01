"""Read views that keep private corpus entries out of MCP tools and prompts."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from contextvars import ContextVar
from copy import copy
from dataclasses import replace
from functools import wraps
from inspect import isawaitable

from khonliang.knowledge.store import KnowledgeStore, Tier
from khonliang_bus.context import origin_is_trusted

from researcher.ocr import OCRError
from researcher.self_catalog import entry_sensitivity_facets


class _Scoped:
    def __init__(self, original, current: ContextVar, attribute: str | None = None):
        self._original = original
        self._current = current
        self._attribute = attribute

    def __getattr__(self, key):
        active = self._current.get()
        if active is None:
            if self._attribute == "knowledge" and key == "get_axioms_text" and not origin_is_trusted():
                return _KnowledgeView(self._original, set(), set()).get_axioms_text
            target = self._original
        else:
            target = getattr(active, self._attribute) if self._attribute else active
        return getattr(target, key)


def _blob_ids(db_path: str) -> list[str]:
    with closing(sqlite3.connect(db_path)) as conn:
        return [row[0] for row in conn.execute("""
            SELECT DISTINCT coalesce(json_extract(metadata, '$.source_blob'), json_extract(metadata, '$.blob_id')) AS blob
            FROM knowledge WHERE typeof(blob) = 'text' AND blob != ''
        """)]


class _KnowledgeView:
    def __init__(self, store, public_blobs: set[str], withheld: set[str]):
        self._store = store
        self.db_path = getattr(store, "db_path", None)
        self._public_blobs = public_blobs
        self._withheld = withheld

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
        if not allowed:
            self._withheld.add(entry.metadata.get("parent_id") or entry.id)
        return allowed

    def get(self, entry_id):
        value = self._store.get(entry_id)
        return value if value is not None and self._public(value) else None

    def search(self, query, scope=None, tier=None, limit=10):
        if limit == 0:
            return []
        # Discard private candidates before applying the public result budget.
        rows = [entry for entry in self._store.search(query, scope=scope, tier=tier, limit=-1)
                if self._public(entry)]
        return rows if limit < 0 else rows[:limit]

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
    def __init__(self, store, knowledge: _KnowledgeView, withheld: set[str]):
        self._store = store
        self.db_path = getattr(store, "db_path", None)
        self._knowledge = knowledge
        self._withheld = withheld
        self._visibility = {}

    def _filter(self, triples, limit):
        rows = []
        for triple in triples:
            public = {}
            for source in triple.sources:
                if source not in self._visibility:
                    prefix, sep, entry_id = source.partition(":")
                    visible = bool(sep and prefix in ("paper", "idea") and self._knowledge.get(entry_id))
                    self._visibility[source] = visible
                    if not visible:
                        self._withheld.add(entry_id if sep and prefix in ("paper", "idea") else f"triple:{source}")
                if self._visibility[source]:
                    public[source] = triple.confidence_for(source)
            if public:
                rows.append(replace(triple, source="\n".join(public), confidence=max(public.values()),
                                    source_confidences=public))
        rows.sort(key=lambda triple: triple.confidence, reverse=True)
        return rows if limit is None or limit < 0 else rows[:limit]

    def get(self, subject=None, predicate=None, obj=None, min_confidence=0.0, limit=None):
        rows = self._filter(self._store.get(subject=subject, predicate=predicate, obj=obj,
                                            min_confidence=min_confidence), None)
        eligible = [row for row in rows if row.confidence >= min_confidence]
        return eligible if limit is None or limit < 0 else eligible[:limit]

    def search(self, query, limit=20):
        return self._filter(self._store.search(query, limit=-1), limit)

    def build_context(self, subjects=None, predicates=None, max_triples=20, min_confidence=0.3):
        eligible = (triple for triple in self.get(min_confidence=min_confidence)
                    if (triple.subject in subjects if subjects else not predicates or triple.predicate in predicates)
                    and triple.confidence >= min_confidence)
        from itertools import islice

        return "\n".join(f"{t.subject} {t.predicate} {t.object} ({t.confidence:.0%})"
                         for t in islice(eligible, max(0, max_triples)))

    def add(self, *args, **kwargs):
        return self._store.add(*args, **kwargs)

    def remove_source(self, *args, **kwargs):
        return self._store.remove_source(*args, **kwargs)


class _DigestView:
    def __init__(self, store, knowledge: _KnowledgeView, withheld: set[str]):
        self._store = store
        self._knowledge = knowledge
        self._withheld = withheld

    def get_since(self, **kwargs):
        rows = []
        for i, event in enumerate(self._store.get_since(**kwargs)):
            metadata = event.metadata or {}
            entry_id = metadata.get("entry_id") or metadata.get("idea_id")
            if entry_id and self._knowledge.get(entry_id):
                rows.append(event)
            else:
                self._withheld.add(entry_id or f"digest:{i}")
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

    async def _public_blobs(self) -> set[str]:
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

            withheld = set()
            pipeline = copy(self._original)
            pipeline.knowledge = _KnowledgeView(pipeline.knowledge, await self._public_blobs(), withheld)
            pipeline.triples = _TripleView(pipeline.triples, pipeline.knowledge, withheld)
            pipeline.digest = _DigestView(pipeline.digest, pipeline.knowledge, withheld)
            token = self._view.set(pipeline)
            try:
                result = fn(*args, **kwargs)
                if isawaitable(result):
                    result = await result
            finally:
                self._view.reset(token)
            if not withheld:
                return result
            if isinstance(result, str) and result.startswith("{"):
                try:
                    payload = json.loads(result)
                except ValueError:
                    pass
                else:
                    payload["private_sources_withheld"] = len(withheld)
                    return json.dumps(payload)
            return f"{result}\n\nPrivate sources withheld: {len(withheld)}."

        return scoped
