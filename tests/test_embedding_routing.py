import socket

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from researcher.pipeline import create_pipeline
from researcher.synthesizer import Synthesizer


@pytest.mark.asyncio
@pytest.mark.parametrize("dispatcher_reachable", [True, False])
async def test_relevance_and_dedup_share_the_configured_embedder(tmp_path, dispatcher_reachable):
    requests = []
    dispatcher_app = web.Application()
    fallback_app = web.Application()

    def embed_at(endpoint):
        async def embed(request):
            data = await request.json()
            requests.append((
                endpoint, request.headers["X-Khonliang-Role"],
                request.headers["X-Khonliang-Caller"], data,
            ))
            vectors = [[1.0, 0.0]] if isinstance(data["input"], str) else [
                [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]
            ]
            return web.json_response({"embeddings": vectors})
        return embed

    dispatcher_app.router.add_post("/api/embed", embed_at("dispatcher"))
    fallback_app.router.add_post("/api/embed", embed_at("fallback"))
    with socket.socket() as unlistened:
        unlistened.bind(("127.0.0.1", 0))
        async with TestServer(dispatcher_app) as dispatcher, TestServer(fallback_app) as fallback:
            shim_url = (
                str(dispatcher.make_url("/")) if dispatcher_reachable
                else f"http://127.0.0.1:{unlistened.getsockname()[1]}"
            )
            config = tmp_path / "config.yaml"
            config.write_text(
                f"db_path: {tmp_path / 'researcher.db'}\n"
                f"ollama_url: {shim_url}\n"
                f"ollama_fallback_url: {fallback.make_url('/')}\n"
                "bus_agent_id: config-caller\n"
                "models:\n  embedder: custom-embed\n"
                "projects:\n  routing:\n    description: dispatcher project\n"
            )
            pipeline = create_pipeline(str(config), caller="researcher-test")
            assert await pipeline.relevance.score("paper", "text") == {"routing": 1.0}
            synth = Synthesizer(
                pipeline.knowledge, pipeline.triples, pipeline.pool, pipeline.relevance
            )
            ranked = [
                ("first", {"routing": 3}), ("duplicate", {"routing": 2}),
                ("distinct", {"routing": 1}),
            ]
            deduped = await synth._deduplicate_concepts(ranked, max_per_cluster=1)
            assert deduped == [ranked[0], ranked[2]]

    endpoint = "dispatcher" if dispatcher_reachable else "fallback"
    assert requests == [
        (endpoint, "embedder", "researcher-test", {"model": "custom-embed", "input": inputs})
        for inputs in ("dispatcher project", "paper\n\ntext", ["first", "duplicate", "distinct"])
    ]
