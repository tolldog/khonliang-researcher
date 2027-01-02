"""Keep only triples whose terms occur in what the extractor read.

The extractor sometimes copies its prompt's example entities into a paper
(``X evaluates_on HumanEval`` for papers that never mention HumanEval). A term
is grounded when every significant word of it occurs in the paper's text or
summary; a term of three or more distinct significant words may miss one, so
a paraphrase such as "traditional annotation methods" survives.

This is a necessary check, not a sufficient one: it proves the entities are
mentioned, not that the paper asserts the relation between them.

Matching folds case and accents (Schünemann = Schunemann), repairs PDF line-wrap
hyphens, treats a hyphenated pair as its joined word too (Human-Eval =
HumanEval), drops a plural ``s``, and keeps identifiers: words with digits and
short upper-case words (C, R, GPT-5) count. Literal ``<placeholder>`` values and
a bare ``paper`` object are never grounded; ``paper`` as a subject is the
document itself.
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Dict, Iterable, Iterator, List, Set, Tuple

_WORD = re.compile(r"[a-z0-9]+")
_HYPHEN_PAIR = re.compile(r"([a-z0-9]+)-([a-z0-9]+)")
_WRAP = re.compile(r"(\w)-\s*\n\s*(\w)")
_PLACEHOLDER = re.compile(r"\s*<[^<>]*>\s*$")
_STOP = frozenset({
    "the", "and", "for", "with", "from", "into", "via", "its", "their", "this", "that",
    "are", "was", "use", "using", "based", "new", "paper", "approach", "method",
    "methods", "model", "models",
})


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def vocabulary(*texts: str) -> Set[str]:
    words: Set[str] = set()
    for text in texts:
        if not text:
            continue
        folded = _fold(_WRAP.sub(r"\1\2", text))
        words.update(_stem(w) for w in _WORD.findall(folded))
        words.update(a + b for a, b in _HYPHEN_PAIR.findall(folded))
    return words


def summary_texts(summary: Any) -> List[str]:
    """The string values of a summary (dict, or its JSON text): never its keys,
    and with JSON escapes decoded, so neither counts as evidence."""
    if isinstance(summary, str):
        try:
            summary = json.loads(summary)
        except ValueError:
            return [summary]

    def walk(value: Any) -> Iterator[str]:
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            for v in value.values():
                yield from walk(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                yield from walk(v)

    return list(walk(summary))


def _significant(term: str) -> Tuple[Set[str], Set[str]]:
    """``(words, identifiers)``: identifiers (digits, short upper-case words)
    count however short and must always match."""
    words, identifiers = set(), set()
    for raw in re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", term)):
        for word in _WORD.findall(_fold(raw)):
            word = _stem(word)
            if word in _STOP:
                continue
            if any(c.isdigit() for c in word) or (len(word) <= 2 and raw.isupper()):
                identifiers.add(word)
            elif len(word) > 2:
                words.add(word)
    return words, identifiers


def term_grounded(term: str, vocab: Set[str], *, subject: bool = False) -> bool:
    if not term.strip() or _PLACEHOLDER.match(term):
        return False
    if term.strip().casefold() == "paper":
        return subject
    words, identifiers = _significant(term)
    if any(i not in vocab for i in identifiers):
        return False
    joined = _stem("".join(_WORD.findall(_fold(term))))
    if len(words) + len(identifiers) > 1 and joined in vocab:
        return True  # "Hash RAG" / "Hash-RAG" against "HashRAG"
    missing = sum(w not in vocab for w in words)
    return missing == 0 or (len(words) >= 3 and missing == 1)


def triple_grounded(subject: str, obj: str, vocab: Set[str]) -> bool:
    return term_grounded(subject, vocab, subject=True) and term_grounded(obj, vocab)


def ground_triples(
    triples: Iterable[Dict[str, Any]], vocab: Set[str]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """``(kept, dropped)``: a triple is dropped if its subject or object is ungrounded."""
    kept, dropped = [], []
    for triple in triples:
        ok = triple_grounded(str(triple.get("subject") or ""), str(triple.get("object") or ""), vocab)
        (kept if ok else dropped).append(triple)
    return kept, dropped
