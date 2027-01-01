"""Local-only synchronous chat through the dispatcher admission queue."""

import aiohttp


LOCALITIES = ("gpu_local", "cpu_local")
SUBMIT_URL = "http://127.0.0.1:8790/v1/submit"


class DispatchError(RuntimeError):
    def __init__(self, message: str, *, repeat_limit: bool = False):
        super().__init__(message)
        self.repeat_limit = repeat_limit


async def submit_local_chat(
    session: aiohttp.ClientSession, *, caller: str, role: str, model: str,
    messages: list[dict], timeout_s: float, schema: dict | None = None,
    options: dict | None = None, top_logprobs: int | None = None,
) -> dict:
    payload = {
        "model": model, "messages": messages, "caller": caller,
        "metadata": {"role": role}, "mode": "sync", "queue": "default",
        "timeout_s": timeout_s, "requirements": {"locality_acceptable": list(LOCALITIES)},
        "options": {"temperature": 0, **(options or {})},
    }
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
                raise DispatchError(
                    f"Local dispatcher returned HTTP {response.status}",
                    repeat_limit="repeat limit" in str(body).lower(),
                )
            body = await response.json()
    except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
        raise DispatchError(f"Local dispatcher request failed ({type(exc).__name__})") from None
    if not isinstance(body, dict) or body.get("locality") not in LOCALITIES:
        raise DispatchError("Dispatcher did not attest a local execution")
    result = body.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("text"), str):
        raise DispatchError("Local dispatcher did not return text")
    if result.get("stop_reason") in {"length", "cancelled"}:
        raise DispatchError("Local dispatcher did not complete generation")
    return result
