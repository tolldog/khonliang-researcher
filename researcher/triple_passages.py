"""Passage provenance for triples.

A triple's source token stays ``paper:<entry_id>``: graph builders, the
synthesizer and the librarian parse that token as an entry id, so a
``#<passage_id>`` suffix would read as a dead link. The passages a triple
was drawn from are recorded here instead, keyed by the triple's identity
(subject, normalized predicate, object) in the researcher's own db.

Reads join ``triples``, so a link whose triple was removed (re-distill,
strike, decay) is never returned even before its row is cleaned up.
"""

from __future__ import annotations

import sqlite3
from typing import Iterable, List, Tuple

_SCHEMA = """
CREATE TABLE IF NOT EXISTS triple_passages (
    subject     TEXT NOT NULL COLLATE NOCASE,
    predicate   TEXT NOT NULL,
    object      TEXT NOT NULL COLLATE NOCASE,
    passage_id  TEXT NOT NULL,
    entry_id    TEXT NOT NULL,
    PRIMARY KEY (subject, predicate, object, passage_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_triple_passages_object ON triple_passages(object);
CREATE INDEX IF NOT EXISTS idx_triple_passages_entry ON triple_passages(entry_id);
"""


class TriplePassageStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        conn = sqlite3.connect(db_path)
        try:
            conn.executescript(_SCHEMA)
        finally:
            conn.close()

    def link(
        self, entry_id: str, subject: str, predicate: str, obj: str, passage_ids: Iterable[str]
    ) -> None:
        """Record that the triple was drawn from ``passage_ids`` of ``entry_id``.

        ``predicate`` must already be normalized the way ``TripleStore``
        stores it."""
        rows = [(subject, predicate, obj, pid, entry_id) for pid in dict.fromkeys(passage_ids)]
        if not rows:
            return
        conn = sqlite3.connect(self.db_path)
        try:
            conn.executemany(
                "INSERT OR IGNORE INTO triple_passages "
                "(subject, predicate, object, passage_id, entry_id) VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            conn.commit()
        finally:
            conn.close()

    def remove_entry(self, entry_id: str) -> int:
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.execute("DELETE FROM triple_passages WHERE entry_id = ?", (entry_id,))
            conn.commit()
            return cur.rowcount
        finally:
            conn.close()

    def remove_triple(self, entry_id: str, subject: str, predicate: str, obj: str) -> int:
        """Drop ``entry_id``'s links for one triple (``predicate`` normalized)."""
        conn = sqlite3.connect(self.db_path)
        try:
            cur = conn.execute(
                "DELETE FROM triple_passages WHERE entry_id = ? AND subject = ? "
                "AND predicate = ? AND object = ?",
                (entry_id, subject, predicate, obj),
            )
            conn.commit()
            return cur.rowcount
        finally:
            conn.close()

    def passages_for(self, concept: str, limit: int) -> List[Tuple[str, str]]:
        """``(entry_id, passage_id)`` of passages stating a live triple about
        ``concept`` (as subject or object), highest triple confidence first."""
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT tp.entry_id, tp.passage_id, MAX(t.confidence) AS c "
                "FROM triple_passages tp JOIN triples t "
                "ON t.subject = tp.subject AND t.predicate = tp.predicate "
                "AND t.object = tp.object "
                "WHERE tp.subject = ? OR tp.object = ? "
                "GROUP BY tp.entry_id, tp.passage_id ORDER BY c DESC LIMIT ?",
                (concept, concept, limit),
            ).fetchall()
        finally:
            conn.close()
        return [(e, p) for e, p, _ in rows]
