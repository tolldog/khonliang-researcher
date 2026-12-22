"""Researcher-specific Ollama routing for the shared relevance scorer."""

import asyncio
import logging
from typing import Any

import aiohttp
from khonliang.client import OllamaClient
from khonliang_researcher import RelevanceScorer as BaseRelevanceScorer
from khonliang_researcher.relevance import DEFAULT_EMBED_MODEL, DEFAULT_THRESHOLD

logger = logging.getLogger(__name__)


class RelevanceScorer(BaseRelevanceScorer):
    def __init__(
        self,
        targets: dict[str, dict[str, Any]],
        ollama_url: str = "http://localhost:11434",
        model: str = DEFAULT_EMBED_MODEL,
        threshold: float = DEFAULT_THRESHOLD,
        blackboard=None,
        *,
        fallback_base_url: str | None = None,
        caller: str = "researcher-primary",
    ):
        super().__init__(targets, ollama_url, model, threshold, blackboard)
        self._fallback_base_url = fallback_base_url
        self._caller = caller

    async def embed(self, inputs: str | list[str]) -> list[list[float]]:
        """Embed text for relevance scoring or concept deduplication."""
        client = OllamaClient(
            model=self.model,
            base_url=self.ollama_url,
            fallback_base_url=self._fallback_base_url,
            headers={"X-Khonliang-Role": "embedder", "X-Khonliang-Caller": self._caller},
            timeout=30,
            model_timeouts={self.model: 30},
        )
        try:
            return await client.embed(inputs)
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as error:
            logger.warning("Embedding failed: %s", error)
            return []
        finally:
            await client.close()

    async def _embed(self, text: str) -> list[float] | None:
        embeddings = await self.embed(text)
        return embeddings[0] if embeddings else None
