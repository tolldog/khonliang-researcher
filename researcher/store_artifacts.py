"""Researcher-side helpers for the opt-in Store artifact backend."""

from __future__ import annotations

import hashlib

from khonliang_bus.store_client import ArtifactMetadata, StoreClient, StoreError, StoreUnavailable

_GET_MAX_CHARS = 20_000  # Store's per-call text window, measured in characters.


def _store_error(exc: StoreError) -> dict[str, str]:
    return {"error": str(exc), "error_code": exc.code}


async def _read_artifact_body(store: StoreClient, artifact_id: str) -> tuple[str, ArtifactMetadata]:
    """Read all character windows and verify the original UTF-8 byte identity."""
    chunks: list[str] = []
    digest = hashlib.sha256()
    offset = byte_count = 0
    metadata = None
    while True:
        page = await store.artifact_get(artifact_id, offset=offset, max_chars=_GET_MAX_CHARS)
        current, text, truncated = page["artifact"], page["text"], page["truncated"]
        if (
            not isinstance(current, dict) or current.get("id") != artifact_id
            or not isinstance(current.get("sha256"), str)
            or type(current.get("size_bytes")) is not int
            or not isinstance(text, str) or not isinstance(truncated, bool)
        ):
            raise StoreUnavailable(f"artifact {artifact_id}: invalid Store read window")
        if metadata is None:
            metadata = current
        elif current["sha256"] != metadata["sha256"] or current["size_bytes"] != metadata["size_bytes"]:
            raise StoreUnavailable(f"artifact {artifact_id}: body identity changed during read")
        try:
            data = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise StoreUnavailable(f"artifact {artifact_id}: Store returned invalid UTF-8 text") from exc
        byte_count += len(data)
        if truncated and (not text or byte_count >= metadata["size_bytes"]):
            raise StoreUnavailable(f"artifact {artifact_id}: inconsistent Store read continuation")
        digest.update(data)
        chunks.append(text)
        if not truncated:
            break
        offset += len(text)

    if byte_count != metadata["size_bytes"] or digest.hexdigest() != metadata["sha256"]:
        raise StoreUnavailable(f"artifact {artifact_id}: Store body size or SHA-256 mismatch")
    return "".join(chunks), metadata
