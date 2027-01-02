"""Local-only synchronous chat through the dispatcher admission queue."""

import aiohttp
from khonliang.dispatch_hints import current_dispatch_hints


LOCALITIES = ("gpu_local", "cpu_local")
SUBMIT_URL = "http://127.0.0.1:8790/v1/submit"

_DISPATCH_QUEUES = {"batch": "batch", "ingest": "default", "interactive": "default"}


def dispatch_queue(config: dict, kind: str) -> str:
    """Resolve a workload's dispatcher queue, including partial overrides."""
    return (config.get("dispatch_queues") or {}).get(kind, _DISPATCH_QUEUES[kind])


class DispatchError(RuntimeError):
    def __init__(
        self, message: str, *, status: int | None = None,
        repeat_limit: bool = False, stop_reason: str | None = None,
    ):
        super().__init__(message)
        self.status = status
        self.repeat_limit = repeat_limit
        self.stop_reason = stop_reason


async def submit_local_chat(
    session: aiohttp.ClientSession, *, caller: str, role: str, model: str,
    messages: list[dict], timeout_s: float, schema: dict | None = None,
    options: dict | None = None, top_logprobs: int | None = None,
) -> dict:
    hints = current_dispatch_hints()
    metadata = {"role": role}
    if hints and hints.logical_job_id:
        metadata["logical_job_id"] = hints.logical_job_id
    payload = {
        "model": model, "messages": messages, "caller": caller,
        "metadata": metadata, "mode": "sync",
        "queue": (hints.queue if hints else None) or "default",
        "timeout_s": timeout_s, "requirements": {"locality_acceptable": list(LOCALITIES)},
        "options": {"temperature": 0, **(options or {})},
    }
    if hints and hints.est_s is not None:
        payload["est_s"] = hints.est_s
    if schema is not None:
        payload["format"] = schema
    if top_logprobs is not None:
        payload.update(logprobs=True, top_logprobs=top_logprobs)
    try:
        async with session.post(SUBMIT_URL, json=payload, allow_redirects=False) as response:
            if response.status != 200:
                try:
                    body = await response.json()
                except (aiohttp.ContentTypeError, ValueError):
                    body = None
                error = body.get("error") if isinstance(body, dict) else None
                detail = (
                    error.get("message") if isinstance(error, dict)
                    and error.get("code") == "dispatcher.engine_error" else None
                )
                raise DispatchError(
                    f"Local dispatcher returned HTTP {response.status}",
                    status=response.status,
                    repeat_limit=isinstance(detail, str) and "repeat limit" in detail.lower(),
                )
            body = await response.json()
    except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
        raise DispatchError(f"Local dispatcher request failed ({type(exc).__name__})") from None
    if not isinstance(body, dict) or body.get("locality") not in LOCALITIES:
        raise DispatchError("Dispatcher did not attest a local execution")
    result = body.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("text"), str):
        raise DispatchError("Local dispatcher did not return text")
    if (stop_reason := result.get("stop_reason")) in {"length", "cancelled"}:
        raise DispatchError("Local dispatcher did not complete generation", stop_reason=stop_reason)
    return result
