"""Query construction and relevance ranking for paper search.

arXiv's API ORs bare terms: ``all:LLM cascade routing`` matched 1.7M papers
and ranked astronomy data models above LLM cascades
(bug_khonliang-researcher_afd3e2bc). A strict AND of every term over-corrects
(zero hits for the same query), so ``arxiv_search_query`` asks for a quorum:
papers containing most of the query's content terms, which arXiv's scoring
ranks by how many clauses each paper satisfies.

``lexical_relevance`` scores a result by query-term coverage so merged
results from several engines can be reranked against the query.
"""

import itertools
import re

# English function words plus filler that carries no topic. Lowercase.
_STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because
been before being below between both but by can could did do does doing down
during each few for from further had has have having how i if in into is it
its itself just more most no nor not of off on once only or other our out over
own same should so some such than that the their them then there these they
this those through to too under until up very via was we were what when where
which while who whom why will with within without would you your andnot
""".split())

# Quorum clauses grow as C(terms, 3). Measured against export.arxiv.org for
# a 25-result page: 6 terms (20 clauses) ~4s, 7 (35) ~8s, 8 (56) HTTP 500
# after 32s, 70+ clauses HTTP 400. Later terms are dropped past the cap.
_MAX_TERMS = 6
_QUORUM = 3

_TOKEN_RE = re.compile(r"[\w][\w+.\-]*")


def query_terms(query: str) -> list[str]:
    """Content terms of ``query``: tokenized, stopwords dropped, deduplicated
    case-insensitively, original order and case kept.

    Falls back to every token when the query is all stopwords, so a query
    like "to be or not to be" still searches for something.
    """
    tokens = [t.rstrip(".-") for t in _TOKEN_RE.findall(query)]
    tokens = [t for t in tokens if t]
    content = [t for t in tokens if t.lower() not in _STOPWORDS] or tokens
    seen: set[str] = set()
    terms = []
    for term in content:
        key = term.lower()
        if key not in seen:
            seen.add(key)
            terms.append(term)
    return terms


def arxiv_search_query(query: str) -> str:
    """arXiv ``search_query`` requiring most of the query's content terms.

    One or two terms: all must match. Three or more: any ``n - 1`` of the
    first ``_MAX_TERMS``, at most ``_QUORUM``, must match; arXiv ranks papers
    matching more clauses first. Terms are quoted, which neutralizes arXiv
    query syntax in user input (``AND``, ``ti:``, parentheses).
    Returns "" when the query has no searchable terms.
    """
    terms = query_terms(query)[:_MAX_TERMS]
    clauses = [f'all:"{t}"' for t in terms]
    if len(clauses) <= 2:
        return " AND ".join(clauses)
    quorum = min(_QUORUM, len(clauses) - 1)
    return " OR ".join(
        "(" + " AND ".join(combo) + ")"
        for combo in itertools.combinations(clauses, quorum)
    )


def _stem(term: str) -> str:
    term = term.lower()
    if len(term) > 4 and term.endswith("s") and not term.endswith("ss"):
        return term[:-1]
    return term


def term_patterns(terms: list[str]) -> list[re.Pattern]:
    """Word-prefix matchers for ``terms`` ("model" matches "models",
    "classifiers" matches "classifier"); compile once per query."""
    return [re.compile(r"\b" + re.escape(_stem(t)), re.IGNORECASE) for t in terms]


def lexical_relevance(patterns: list[re.Pattern], title: str, abstract: str) -> float:
    """Query-term coverage in [0, 1]: share of terms found in title or
    abstract, with title hits weighted extra."""
    if not patterns:
        return 0.0
    body = f"{title} {abstract}"
    body_hits = sum(1 for p in patterns if p.search(body))
    title_hits = sum(1 for p in patterns if p.search(title))
    return (body_hits + 0.5 * title_hits) / (1.5 * len(patterns))
