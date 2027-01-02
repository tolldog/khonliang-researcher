"""Keep only triples whose terms occur in what the extractor read.

The extractor sometimes copies its prompt's example entities into a paper
(``X evaluates_on HumanEval`` for papers that never mention HumanEval). This
check proves a triple's entities are mentioned in the paper's text or
summary. It does not prove the paper asserts the relation between them.

A term is split into identifiers and plain words:

- identifiers (letters mixed with digits, an upper-case acronym, a word of at
  most two letters) must appear exactly, unstemmed; a model id or version must
  also appear as one contiguous span (``Llama 3.1`` is not ``Llama 1.3``);
- plain words and bare numbers may match after accent folding and plural
  stripping; a term of three or more distinct ones may miss one, and of
  eight or more a quarter (paraphrases such as "600 billion token public
  extract", or a finding restated as a clause).

A term with no token at all ("new model", "++") is never grounded. Neither is
a prompt placeholder (``<benchmark named in the summary>``) or ``paper`` as an
object; ``paper`` as a subject is the document itself. PDF line-wrap hyphens
are repaired within a paragraph, and hyphenated identifiers (Hash-RAG,
Human-Eval) also match their joined form.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Set, Tuple

_TOKEN = re.compile(r"[^\W_]+")
_WRAP = re.compile(r"(\w)-[ \t]*\n[ \t]*(\w)")  # one line break, not a paragraph
_HYPHENATED = re.compile(r"[^\W_]+(?:-[^\W_]+)+")
_CITATION = re.compile(r"\[P\d+(?:\s*,\s*P\d+)*\]")
_PLACEHOLDER = re.compile(r"\s*<\s*[A-Za-z]+(?:\s+[A-Za-z]+){2,}\s*>\s*$")
# A model id or version (GPT-4o, Llama 3.1, X100S): must match as one span.
_VERSIONED = re.compile(r"\d[.\-]\d|[^\W\d_]-?\d|\d[^\W\d_]")
_STOP = frozenset({
    "the", "and", "for", "with", "from", "into", "via", "its", "their", "this", "that",
    "are", "was", "use", "using", "based", "new", "paper", "approach", "method",
    "methods", "model", "models",
})


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _compact(text: str) -> str:
    return "".join(_TOKEN.findall(_nfc(text)))


@dataclass
class Vocabulary:
    exact: Set[str] = field(default_factory=set)    # NFC tokens, for identifiers
    loose: Set[str] = field(default_factory=set)    # folded + stemmed, for plain words
    compact: List[str] = field(default_factory=list)  # separator-free text, for spans


def vocabulary(*texts: str) -> Vocabulary:
    vocab = Vocabulary()
    for text in texts:
        if not text:
            continue
        text = _WRAP.sub(r"\1\2", text)
        exact = _TOKEN.findall(_nfc(text))
        vocab.exact.update(exact)
        vocab.loose.update(_stem(_fold(w)) for w in exact)
        # "600B" also supplies the number 600 to a paraphrase ("600 billion").
        vocab.loose.update(n for w in exact if not w.isdigit() for n in re.findall(r"\d+", w))
        for span in _HYPHENATED.findall(text):
            parts = span.split("-")
            if any(p[:1].isupper() or any(c.isdigit() for c in p) for p in parts[1:]):
                joined = _nfc("".join(parts))  # Hash-RAG -> hashrag
                vocab.exact.add(joined)
                vocab.loose.add(_stem(_fold(joined)))
        vocab.compact.append(_compact(text))
    return vocab


def summary_texts(summary: Any) -> List[str]:
    """The values of a summary (dict, or its JSON text) as text: never its
    keys or ``[P#]`` citation labels, and with JSON escapes decoded."""
    if isinstance(summary, str):
        try:
            summary = json.loads(summary)
        except ValueError:
            return [_CITATION.sub(" ", summary)]

    def walk(value: Any) -> Iterator[str]:
        if isinstance(value, str):
            yield _CITATION.sub(" ", value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            yield str(value)
        elif isinstance(value, dict):
            for v in value.values():
                yield from walk(v)
        elif isinstance(value, (list, tuple)):
            for v in value:
                yield from walk(v)

    return list(walk(summary))


def _split(term: str) -> Tuple[Set[str], Set[str]]:
    """``(identifiers, words)`` of a term."""
    identifiers, words = set(), set()
    for raw in _TOKEN.findall(unicodedata.normalize("NFC", term)):
        token = raw.casefold()
        if token in _STOP:
            continue
        if token.isdigit():
            words.add(token)
        elif any(c.isdigit() for c in token) or len(token) <= 2 or (raw.isupper() and len(raw) > 1):
            identifiers.add(token)
        elif not raw.isascii() and not any(c.isascii() for c in raw):
            identifiers.add(token)  # unspaced scripts (CJK, Arabic): exact span below
        else:
            words.add(_stem(_fold(token)))
    return identifiers, words


def term_grounded(term: str, vocab: Vocabulary, *, subject: bool = False) -> bool:
    if not term.strip() or _PLACEHOLDER.match(term):
        return False
    if term.strip().casefold() == "paper":
        return subject
    identifiers, words = _split(term)
    if not identifiers and not words:
        return False  # nothing to find: "new model", "++"
    compact = _compact(term)
    if len(identifiers) + len(words) > 1 and compact in vocab.exact:
        return True  # "Hash RAG" / "Hash-RAG" against "HashRAG"
    if _VERSIONED.search(term) and not any(compact in text for text in vocab.compact):
        return False  # versions and model ids as one span, in order
    for token in identifiers:
        if token not in vocab.exact and not (
            not token.isascii() and any(token in text for text in vocab.compact)
        ):
            return False
    missing = sum(w not in vocab.loose for w in words)
    # A paraphrase may miss one of three plain words, a quarter of longer ones.
    return missing <= (max(1, len(words) // 4) if len(words) >= 3 else 0)


def triple_grounded(subject: str, obj: str, vocab: Vocabulary) -> bool:
    return term_grounded(subject, vocab, subject=True) and term_grounded(obj, vocab)


def ground_triples(
    triples: Iterable[Dict[str, Any]], vocab: Vocabulary
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """``(kept, dropped)``: a triple is dropped if its subject or object is ungrounded."""
    kept, dropped = [], []
    for triple in triples:
        ok = triple_grounded(str(triple.get("subject") or ""), str(triple.get("object") or ""), vocab)
        (kept if ok else dropped).append(triple)
    return kept, dropped
