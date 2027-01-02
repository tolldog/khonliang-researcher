"""Keep only triples whose terms occur in what the extractor read.

The extractor sometimes copies its prompt's example entities into a paper
(``X evaluates_on HumanEval`` for papers that never mention HumanEval). A term
is grounded when every significant word of it occurs in the paper's summary
or text; a term of three or more significant words may miss one, so a
paraphrase such as "traditional annotation methods" survives. The generic
subject ``paper`` needs no grounding.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Set, Tuple

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset({
    "the", "and", "for", "with", "from", "into", "via", "its", "their", "this", "that",
    "are", "was", "use", "using", "based", "new", "paper", "approach", "method",
    "methods", "model", "models",
})


def vocabulary(*texts: str) -> Set[str]:
    return {w for text in texts if text for w in _WORD.findall(text.lower())}


def _significant(term: str) -> List[str]:
    return [w for w in _WORD.findall(term.lower()) if len(w) > 2 and w not in _STOP]


def term_grounded(term: str, vocab: Set[str]) -> bool:
    if term.strip().lower() == "paper":
        return True
    words = _significant(term)
    missing = sum(w not in vocab for w in words)
    return missing == 0 or (len(words) >= 3 and missing == 1)


def ground_triples(
    triples: Iterable[Dict[str, Any]], vocab: Set[str]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """``(kept, dropped)``: a triple is dropped if its subject or object is ungrounded."""
    kept, dropped = [], []
    for triple in triples:
        terms = (str(triple.get("subject") or ""), str(triple.get("object") or ""))
        (kept if all(term_grounded(t, vocab) for t in terms) else dropped).append(triple)
    return kept, dropped
