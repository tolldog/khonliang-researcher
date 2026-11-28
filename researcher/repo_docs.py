"""Distill a repository's docs corpus into normative claims.

Companion to ``fr_researcher_86a810a3``. Extracts the imperative content from
documentation (READMEs, ARCHITECTURE.md, conventions.md, ...) into a compact
artifact suitable for prompt augmentation during code review. The intent is
to hand reviewers a project's "conventions" without forcing the original
10–20k tokens of narrative markdown into every review prompt.

Layering:

* Stateless helpers (``normalize_corpus``, ``compute_corpus_hash``,
  ``cache_fingerprint``) have no I/O at all.
* ``extract_normative_claims`` is also store-free, but it does call the
  LLM via the supplied ``pool``. Use it as the building block when you
  want the transform without the cache.
* ``distill_repo_docs`` orchestrates cache lookup, LLM extraction and
  publication through Store.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any
from uuid import uuid4

from khonliang_bus.store_client import StoreClient, StoreError, StoreUnavailable

from researcher.store_artifacts import _read_artifact_body, _store_error


NORMATIVE_CLAIM_PROMPT_VERSION = "v1"

# Only prompt versions backed by a real prompt may be requested. ``v1`` maps
# to NORMATIVE_CLAIM_PROMPT; there is no registry yet, so anything else would
# cache-key and label an artifact under a prompt that was never run — and
# poison the cache once that version name later gets a real prompt. Reject up
# front. Grow this set (and add a prompt lookup) when a v2 prompt lands.
SUPPORTED_PROMPT_VERSIONS = frozenset({NORMATIVE_CLAIM_PROMPT_VERSION})

NORMATIVE_CLAIM_PROMPT = """\
You are extracting normative content from a project's documentation. Your
output will be used as context for code review.

INCLUDE:
- Imperative rules: "must", "must not", "always", "never", "do not"
- Invariants and constraints stated as facts about how the system works
- Architectural decisions and conventions (naming, error handling, layering)
- Explicit "do/don't" patterns and anti-patterns

EXCLUDE:
- Narrative, motivation, history
- Examples (unless they are stating a rule)
- Backstory or rationale paragraphs
- "Welcome to <project>" boilerplate

OUTPUT FORMAT:
- Flat bulleted list, one rule per line, starting with "- "
- Each line prefixed with `[source:<path>]` to preserve provenance
- Preserve surprising or project-specific rules verbatim; do NOT paraphrase,
  generalize, or cluster
- If a section has no normative content, skip it

DOCS:
{corpus}
"""


# Maximum input size sent to the LLM. Larger corpora must be filtered upstream.
# Sized to fit qwen2.5:7b's 32k-token context with room for the prompt
# scaffold + response. Tunable per-call.
MAX_CORPUS_CHARS = 80_000


def normalize_corpus(content: dict[str, str]) -> str:
    """Produce a deterministic ``# <path>\\n<body>\\n\\n`` concatenation.

    Sorted by path. CRLF normalized to LF. Per-line trailing whitespace
    stripped. Same content → same string regardless of dict ordering, so
    ``compute_corpus_hash`` is stable across callers.
    """
    if not isinstance(content, dict):
        raise TypeError("content must be a dict of path -> body strings")
    if not content:
        raise ValueError("content is required")
    blocks = []
    for path in sorted(content.keys()):
        body = content[path]
        if not isinstance(body, str):
            raise TypeError(f"content[{path!r}] must be a string")
        normalized = "\n".join(
            line.rstrip() for line in body.replace("\r\n", "\n").split("\n")
        )
        blocks.append(f"# {path}\n{normalized}\n")
    return "\n".join(blocks)


def compute_corpus_hash(content: dict[str, str]) -> str:
    """SHA-256 of the normalized corpus.

    Stable across callers; insensitive to dict ordering, line-ending style,
    and trailing whitespace.
    """
    return hashlib.sha256(normalize_corpus(content).encode("utf-8")).hexdigest()


def cache_fingerprint(
    *,
    source_sha256: str,
    model: str,
    prompt_version: str,
) -> dict[str, str]:
    """Metadata shape stored on cached distillations; matched on read.

    The triple ``(source_sha256, model, prompt_version)`` is the cache key.
    Changing the prompt or swapping models invalidates prior caches.
    """
    return {
        "source_sha256": source_sha256,
        "model": model,
        "prompt_version": prompt_version,
    }


def fingerprint_matches(metadata: Any, fingerprint: dict[str, str]) -> bool:
    """True if an artifact's metadata carries the same cache fingerprint."""
    if not isinstance(metadata, dict):
        return False
    for key, value in fingerprint.items():
        if metadata.get(key) != value:
            return False
    return True


async def extract_normative_claims(
    content: dict[str, str],
    pool: Any,
    *,
    model_role: str = "summarizer",
    max_corpus_chars: int = MAX_CORPUS_CHARS,
    max_tokens: int = 3000,
) -> dict[str, Any]:
    """Run the LLM extraction over a normalized corpus.

    Pure transform: no caching, no artifact storage. Returns the extracted
    digest plus the effective model string (so callers can include it in
    the cache fingerprint).

    Raises ``ValueError`` if the normalized corpus exceeds
    ``max_corpus_chars``. Callers should pre-filter or chunk upstream;
    automatic chunking is out of scope for v1.
    """
    corpus = normalize_corpus(content)
    if len(corpus) > max_corpus_chars:
        raise ValueError(
            f"docs corpus is {len(corpus)} chars, exceeds max_corpus_chars="
            f"{max_corpus_chars}. Filter docs upstream (e.g. exclude generated "
            f"files or large fixtures) or call with a subset."
        )
    prompt = NORMATIVE_CLAIM_PROMPT.format(corpus=corpus)
    client = pool.get_client(model_role)
    raw = await client.generate(
        prompt=prompt,
        system=(
            "Extract normative content for code review. "
            "Output only the bulleted list."
        ),
        temperature=0.0,
        max_tokens=max_tokens,
    )
    digest = (raw or "").strip()
    return {
        "digest": digest,
        "model": getattr(client, "model", model_role),
        "prompt_version": NORMATIVE_CLAIM_PROMPT_VERSION,
    }


async def distill_repo_docs(
    *,
    content: dict[str, str],
    pool: Any,
    store_client: StoreClient,
    repo_name: str = "",
    model_role: str = "summarizer",
    prompt_version: str = NORMATIVE_CLAIM_PROMPT_VERSION,
    max_corpus_chars: int = MAX_CORPUS_CHARS,
    max_tokens: int = 3000,
    producer: str = "",
) -> dict[str, Any]:
    """End-to-end: compute hash, check cache, run LLM on miss, store result.

    Store discovers live cache entries by producer, kind and
    fingerprint, including imported artifacts with legacy IDs.

    Returns the cache shape on success:
        {
            "artifact_id": str,
            "digest": str,
            "model": str,
            "prompt_version": str,
            "source_sha256": str,
            "cache_hit": bool,
            "repo_name": str,
        }
    Store failures surface as explicit error envelopes. An absent cache
    entry is a miss, not an error.
    """
    if prompt_version not in SUPPORTED_PROMPT_VERSIONS:
        return {
            "error": (
                f"unsupported prompt_version {prompt_version!r}; "
                f"supported: {sorted(SUPPORTED_PROMPT_VERSIONS)}"
            ),
        }
    corpus = normalize_corpus(content)
    source_sha256 = hashlib.sha256(corpus.encode("utf-8")).hexdigest()
    # Resolve the client exactly once: the effective model determines the
    # cache key, and the same client must run the LLM on miss so the stored
    # artifact's model matches the key it's filed under.
    client = pool.get_client(model_role)
    effective_model = getattr(client, "model", model_role)
    fingerprint = cache_fingerprint(
        source_sha256=source_sha256, model=effective_model, prompt_version=prompt_version,
    )
    try:
        artifact_id, cached = await _read_store_cache(store_client, producer, fingerprint)
    except StoreError as exc:
        return _store_error(exc)
    if cached is not None:
        return {
            "artifact_id": artifact_id,
            "digest": cached,
            "model": effective_model,
            "prompt_version": prompt_version,
            "source_sha256": source_sha256,
            "cache_hit": True,
            "repo_name": repo_name,
        }

    # Cache miss: run the LLM against the same client that defined the key.
    if len(corpus) > max_corpus_chars:
        raise ValueError(
            f"docs corpus is {len(corpus)} chars, exceeds max_corpus_chars="
            f"{max_corpus_chars}. Filter docs upstream (e.g. exclude generated "
            f"files or large fixtures) or call with a subset."
        )
    raw = await client.generate(
        prompt=NORMATIVE_CLAIM_PROMPT.format(corpus=corpus),
        system=(
            "Extract normative content for code review. "
            "Output only the bulleted list."
        ),
        temperature=0.0,
        max_tokens=max_tokens,
    )
    digest = (raw or "").strip()
    create_args = {
        "kind": "researcher_distillation",
        "title": f"docs distillation: {repo_name}" if repo_name else "docs distillation",
        "content": digest,
        "content_type": "text/markdown",
        "producer": producer,
        "metadata": {**fingerprint, "repo_name": repo_name, "file_count": len(content)},
    }
    # This key identifies one publication attempt, not the cache row.
    # Store can retain a replay key after eviction, so each cache miss
    # gets a fresh suffix and can be issued a new artifact ID.
    key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode("utf-8")).hexdigest()
    try:
        created = await store_client.artifact_create(
            **create_args, idempotency_key=f"repodocs:{key}:{uuid4().hex}",
        )
    except StoreError as exc:
        return _store_error(exc)
    return {
        "artifact_id": created["id"],
        "digest": digest,
        "model": effective_model,
        "prompt_version": prompt_version,
        "source_sha256": source_sha256,
        "cache_hit": False,
        "repo_name": repo_name,
    }


async def _read_store_cache(
    store: StoreClient, producer: str, fingerprint: dict[str, str],
) -> tuple[str, str | None]:
    # Metadata serves as the persistent mapping. Imported legacy rows
    # already carry this fingerprint, so they need no producer-side rewrite.
    matches = (await store.artifact_list(
        kind="researcher_distillation", producer=producer, metadata=dict(fingerprint), limit=1,
    ))["artifacts"]
    if not isinstance(matches, list):
        raise StoreUnavailable("Store returned an invalid repo-docs cache listing")
    if not matches:
        return "", None
    artifact_id = matches[0].get("id") if isinstance(matches[0], dict) else None
    if not isinstance(artifact_id, str) or not artifact_id:
        raise StoreUnavailable("Store cache entry has no artifact ID")
    text, metadata = await _read_artifact_body(store, artifact_id)
    if (
        metadata.get("kind") != "researcher_distillation"
        or (producer and metadata.get("producer") != producer)
        or not fingerprint_matches(metadata.get("metadata"), fingerprint)
    ):
        raise StoreUnavailable(f"cached artifact {artifact_id} does not match the requested cache key")
    return artifact_id, text.strip()
