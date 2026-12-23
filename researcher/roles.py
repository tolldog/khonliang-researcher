"""LLM distillation roles for research papers.

Three BaseRole subclasses:
  - SummarizerRole: structured paper summary (model selected by paper size)
  - ExtractorRole: relationship triple extraction
  - AssessorRole: project applicability scoring

Summarization tiers and the retry model can be configured under ``models``.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from khonliang.errors import LLMModelNotFoundError, LLMTimeoutError, LLMUnavailableError
from khonliang.roles.base import BaseRole

logger = logging.getLogger(__name__)

# Package data (see pyproject.toml), so a regular non-editable install ships it.
PROMPTS_DIR = Path(__file__).parent / "prompts"

# (max_chars, model, max_input_chars)
_DEFAULT_TIERS = (
    (8_000, "qwen2.5:7b", 8_000),
    (50_000, "qwen2.5:7b", 12_000),
    (None, "qwen2.5:32b", 16_000),
)
_DEFAULT_FALLBACK_MODEL = "qwen2.5:32b"
_FALLBACK_INPUT_LIMIT = 16_000


def parse_summarizer_models(models: Dict[str, Any]) -> Tuple[
    Tuple[Tuple[Optional[int], str, int], ...], str
]:
    """Validate model settings and resolve defaults for the summarizer."""
    if not isinstance(models, dict):
        raise ValueError("models must be a mapping")

    fallback = models.get("summarizer_fallback_model", _DEFAULT_FALLBACK_MODEL)
    if not isinstance(fallback, str) or not fallback.strip():
        raise ValueError("models.summarizer_fallback_model must be a non-empty model name")

    key = "models.summarizer_tiers"
    if "summarizer_tiers" not in models:
        return _DEFAULT_TIERS, fallback.strip()

    raw_tiers = models["summarizer_tiers"]
    if not isinstance(raw_tiers, list) or not raw_tiers:
        raise ValueError(f"{key} must be a non-empty list")

    tiers = []
    previous = 0
    for i, tier in enumerate(raw_tiers):
        path = f"{key}[{i}]"
        if not isinstance(tier, dict):
            raise ValueError(f"{path} must be a mapping")
        if "max_chars" not in tier:
            raise ValueError(f"{path}.max_chars is required")
        max_chars = tier["max_chars"]
        if i == len(raw_tiers) - 1:
            if max_chars is not None:
                raise ValueError(f"{path}.max_chars must be null for the final, unbounded tier")
        else:
            if type(max_chars) is not int or max_chars <= 0:
                raise ValueError(f"{path}.max_chars must be a positive integer before the final tier")
            if max_chars <= previous:
                raise ValueError(f"{path}.max_chars must be strictly ascending")
            previous = max_chars

        model = tier.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"{path}.model must be a non-empty model name")
        max_input_chars = tier.get("max_input_chars")
        if type(max_input_chars) is not int or max_input_chars <= 0:
            raise ValueError(f"{path}.max_input_chars must be a positive integer")
        tiers.append((max_chars, model.strip(), max_input_chars))

    return tuple(tiers), fallback.strip()


class SummarizerRole(BaseRole):
    """Produce a structured JSON summary of a research paper.

    Model is selected based on paper size, with a configured fallback on failure.
    """

    def __init__(
        self, model_pool, domain_rules: Optional[str] = None, *,
        models: Optional[Dict[str, Any]] = None, **kwargs,
    ):
        self._tiers, self._fallback_model = (
            parse_summarizer_models(models) if models is not None
            else (_DEFAULT_TIERS, _DEFAULT_FALLBACK_MODEL)
        )
        super().__init__(
            role="summarizer",
            model_pool=model_pool,
            system_prompt=_build_system_prompt("summarizer.md", domain_rules),
            **kwargs,
        )

    async def handle(
        self, message: str, session_id: str = "", context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        content_length = len(message)
        is_retry = context.get("retry", False) if context else False

        if is_retry:
            model = self._fallback_model
            ctx_limit = _FALLBACK_INPUT_LIMIT
            logger.info("Retry with fallback model %s", model)
        else:
            for max_chars, model, ctx_limit in self._tiers:
                if max_chars is None or content_length <= max_chars:
                    break

        text = message[:ctx_limit] if content_length > ctx_limit else message
        text = _clean_for_json(text)
        prompt = f"Summarize this research paper:\n\n{text}"

        logger.debug(
            "Summarizing %d chars with %s (truncated to %d)",
            content_length, model, min(content_length, ctx_limit),
        )

        try:
            result = await self.client.generate_json(
                prompt=prompt,
                system=self.system_prompt,
                temperature=0.2,
                max_tokens=4000,
                model=model,
                constrained=is_retry,  # Use Ollama native JSON mode on retry
            )
            if not result or (isinstance(result, dict) and len(result) == 0):
                raise ValueError(f"Empty summary from {model}")
            return {"summary": result, "success": True, "model_used": model}
        except Exception as e:
            logger.error("Summarization failed with %s: %s", model, e)

            # Auto-retry once with the fallback model in constrained JSON
            # mode -- also when the fallback IS this model: the first
            # attempt is unconstrained, so a model that answered in prose
            # gets a JSON-mode retry. Same-model retries are skipped for a
            # missing model (won't appear) and for timeouts/unavailability
            # (a second full attempt would double latency under the lock).
            same_model_pointless = model == self._fallback_model and isinstance(
                e, (LLMModelNotFoundError, LLMTimeoutError, LLMUnavailableError)
            )
            if not is_retry and not same_model_pointless:
                logger.info("Auto-retrying with %s", self._fallback_model)
                return await self.handle(
                    message, session_id,
                    context={**(context or {}), "retry": True},
                )

            failure = {"summary": None, "success": False, "error": str(e), "model_used": model}
            if isinstance(e, LLMModelNotFoundError):
                failure["http_status"] = e.status_code
            return failure


class ExtractorRole(BaseRole):
    """Extract semantic triples from a paper summary."""

    def __init__(self, model_pool, domain_rules: Optional[str] = None, **kwargs):
        super().__init__(
            role="extractor",
            model_pool=model_pool,
            system_prompt=_build_system_prompt("extractor.md", domain_rules),
            **kwargs,
        )

    async def handle(
        self, message: str, session_id: str = "", context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        prompt = f"Extract relationship triples from this paper summary:\n\n{message}"
        try:
            result = await self.client.generate_json(
                prompt=prompt,
                system=self.system_prompt,
                temperature=0.1,
                max_tokens=3000,
            )
            # Normalize: might be a list or {"triples": [...]}
            if isinstance(result, dict) and "triples" in result:
                triples = result["triples"]
            elif isinstance(result, list):
                triples = result
            else:
                triples = []
            return {"triples": triples, "success": True}
        except Exception as e:
            logger.error("Extraction failed: %s", e)
            return {"triples": [], "success": False, "error": str(e)}


class AssessorRole(BaseRole):
    """Score a paper's applicability to a specific project."""

    def __init__(self, model_pool, domain_rules: Optional[str] = None, **kwargs):
        super().__init__(
            role="assessor",
            model_pool=model_pool,
            system_prompt=_build_system_prompt("assessor.md", domain_rules),
            **kwargs,
        )

    async def handle(
        self, message: str, session_id: str = "", context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        project_desc = ""
        if context and "project_description" in context:
            project_desc = context["project_description"]

        prompt = f"Paper summary:\n{message}"
        if project_desc:
            prompt += f"\n\nProject description:\n{project_desc}"
        else:
            prompt += "\n\nAssess general applicability to multi-agent LLM systems."

        try:
            result = await self.client.generate_json(
                prompt=prompt,
                system=self.system_prompt,
                temperature=0.2,
                max_tokens=2000,
            )
            return {"assessment": result, "success": True}
        except Exception as e:
            logger.error("Assessment failed: %s", e)
            return {"assessment": None, "success": False, "error": str(e)}


def _clean_for_json(text: str) -> str:
    """Strip content that confuses LLM JSON generation.

    Removes: math notation, LaTeX, unicode math symbols, excessive whitespace.
    Keeps: readable English text, numbers, basic punctuation.
    """
    import re
    # Remove LaTeX math blocks
    text = re.sub(r"\$\$.*?\$\$", "[math]", text, flags=re.DOTALL)
    text = re.sub(r"\$[^$]+\$", "[math]", text)
    # Remove LaTeX commands
    text = re.sub(r"\\[a-zA-Z]+\{[^}]*\}", "", text)
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    # Remove unicode math symbols that break JSON encoding
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _load_prompt(filename: str) -> str:
    """Load a prompt file from the packaged prompts/ directory.

    A missing prompt is an install bug and must fail loudly: the old
    one-line stand-in made every role answer without its instructions
    (summaries came back as prose and every distill failed)."""
    return (PROMPTS_DIR / filename).read_text().strip()


def _build_system_prompt(filename: str, domain_rules: Optional[str]) -> str:
    """Load a role's base prompt and append optional domain rules."""
    base = _load_prompt(filename)
    if domain_rules:
        return f"{base}\n\n{domain_rules}"
    return base
