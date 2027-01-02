"""LLM distillation roles for research papers.

Three BaseRole subclasses:
  - SummarizerRole: structured paper summary (model selected by paper size)
  - ExtractorRole: relationship triple extraction
  - AssessorRole: project applicability scoring

Summarization tiers and the retry model can be configured under ``models``.
"""

import json
import logging
import re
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

# Context budget. Prompt + generated tokens must fit the model's context
# window, or Ollama drops the start of the document (prompt truncation or
# a mid-generation context shift). Ollama's per-request default window is
# 4096 tokens unless `model_num_ctx` sets one for the model.
_DEFAULT_NUM_CTX = 4096
# Output reserve, capped at half the window: room for a thinking model's
# reasoning plus the JSON (qwen3:14b used 760-1560 tokens on 16k-char papers).
_SUMMARY_MAX_TOKENS = 3072
# Conservative chars-per-token for cleaned (ASCII) paper text: a dense
# datasheet measured 3.06; prose runs about 4.
_CHARS_PER_TOKEN = 3
# Prompt template, JSON instruction appended by generate_json, rounding.
_PROMPT_OVERHEAD_TOKENS = 64
_PROMPT_PREFIX = "Summarize this research paper:\n\n"
# Summary-tree reduce: the paper summarizer reads section summaries whose
# points carry passage labels, and cites them back (researcher/summary_tree.py).
_SECTIONS_PREFIX = (
    "Summarize this research paper from its section summaries. Each point ends "
    "with the passage labels it came from, like [P3, P7]. End every entry of "
    "key_findings, methods, results and limitations with the labels of the "
    "points it rests on, in the same [P#] form.\n\n"
)
# Section map: short JSON, so most of the window goes to passage text.
_SECTION_MAX_TOKENS = 1024
_SECTION_PREFIX = "Summarize these passages of one research paper:\n\n"
_PLACEHOLDER_AUTHOR = re.compile(r"\s*(<[^<>]*>|author\s*\d+)\s*$", re.IGNORECASE)


def input_budget_chars(
    client, model: str, system_prompt: str, prefix: str, max_tokens: int
) -> Tuple[int, int]:
    """``(input_chars, max_tokens)`` that fit ``model``'s context window.

    The output reserve is ``max_tokens`` capped at half the window; the rest,
    less the system prompt, prompt prefix and JSON instruction, is input.
    """
    num_ctx = client.num_ctx_for(model) or _DEFAULT_NUM_CTX
    max_tokens = min(max_tokens, num_ctx // 2)
    overhead = (len(system_prompt) + len(prefix)) // _CHARS_PER_TOKEN
    budget = (num_ctx - max_tokens - overhead - _PROMPT_OVERHEAD_TOKENS) * _CHARS_PER_TOKEN
    return budget, max_tokens


def parse_model_num_ctx(value: Any) -> Dict[str, int]:
    """Validate `model_num_ctx` (model name -> Ollama context window)."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("model_num_ctx must be a mapping of model name to context size")
    for model, num_ctx in value.items():
        if not isinstance(model, str) or not model.strip() or model != model.strip():
            raise ValueError(
                "model_num_ctx keys must be model names without surrounding whitespace"
            )
        if type(num_ctx) is not int or num_ctx <= 0:
            raise ValueError(f"model_num_ctx.{model} must be a positive integer")
    return value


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

    def _tier(self, content_length: int) -> Tuple[str, int]:
        for max_chars, model, ctx_limit in self._tiers:
            if max_chars is None or content_length <= max_chars:
                break
        return model, ctx_limit

    def input_chars(self, content_length: int, *, sections: bool = False) -> int:
        """Chars of a ``content_length`` input the first attempt would send.

        A paper longer than this would be cut, so distill summarizes it as a
        tree instead; ``sections=True`` is the budget for that tree's reduce
        input. Measured on cleaned text, which is never longer than raw.
        """
        model, ctx_limit = self._tier(content_length)
        prefix = _SECTIONS_PREFIX if sections else _PROMPT_PREFIX
        budget, _ = input_budget_chars(
            self.client, model, self.system_prompt, prefix, _SUMMARY_MAX_TOKENS
        )
        return max(min(ctx_limit, budget), 0)

    async def handle(
        self, message: str, session_id: str = "", context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        content_length = len(message)
        is_retry = context.get("retry", False) if context else False
        prefix = _SECTIONS_PREFIX if context and context.get("sections") else _PROMPT_PREFIX

        if is_retry:
            model = self._fallback_model
            ctx_limit = _FALLBACK_INPUT_LIMIT
            logger.info("Retry with fallback model %s", model)
        else:
            model, ctx_limit = self._tier(content_length)

        client = self.client
        budget_chars, max_tokens = input_budget_chars(
            client, model, self.system_prompt, prefix, _SUMMARY_MAX_TOKENS
        )

        text = _clean_for_json(message[:ctx_limit])[:max(budget_chars, 0)]
        prompt = f"{prefix}{text}"

        logger.debug(
            "Summarizing %d chars with %s (sending %d)", content_length, model, len(text),
        )

        try:
            if budget_chars <= 0:
                raise ValueError(
                    f"Context window for {model} leaves no room for the paper; "
                    "raise model_num_ctx for it"
                )
            result = await client.generate_json(
                prompt=prompt,
                system=self.system_prompt,
                temperature=0.2,
                max_tokens=max_tokens,
                model=model,
                constrained=is_retry,  # Use Ollama native JSON mode on retry
            )
            if not result or (isinstance(result, dict) and len(result) == 0):
                raise ValueError(f"Empty summary from {model}")
            if isinstance(result, dict) and isinstance(result.get("authors"), list):
                # The schema's example authors ("Author 1") sometimes come back verbatim.
                result["authors"] = [
                    a for a in result["authors"] if not _PLACEHOLDER_AUTHOR.match(str(a))
                ]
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


class SectionSummarizerRole(BaseRole):
    """Summarize a run of labelled passages (or of lower-level section
    summaries) into a gist plus points that cite passage labels.

    The map and intermediate-reduce step of the summary tree
    (researcher/summary_tree.py). Model: the ``section_summarizer`` pool
    role, which defaults to the summarizer's model.
    """

    def __init__(self, model_pool, domain_rules: Optional[str] = None, **kwargs):
        super().__init__(
            role="section_summarizer",
            model_pool=model_pool,
            system_prompt=_build_system_prompt("section_summarizer.md", domain_rules),
            **kwargs,
        )

    def input_chars(self) -> int:
        budget, _ = input_budget_chars(
            self.client, self.client.model, self.system_prompt, _SECTION_PREFIX,
            _SECTION_MAX_TOKENS,
        )
        return max(budget, 0)

    async def handle(
        self, message: str, session_id: str = "", context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        _, max_tokens = input_budget_chars(
            self.client, self.client.model, self.system_prompt, _SECTION_PREFIX,
            _SECTION_MAX_TOKENS,
        )
        try:
            result = await self.client.generate_json(
                prompt=f"{_SECTION_PREFIX}{message}",
                system=self.system_prompt,
                temperature=0.2,
                max_tokens=max_tokens,
            )
            if not isinstance(result, dict) or not str(result.get("summary") or "").strip():
                raise ValueError("section summary missing 'summary'")
            points = result.get("points")
            return {
                "summary": str(result["summary"]).strip(),
                "points": points if isinstance(points, list) else [],
                "success": True,
            }
        except Exception as e:
            logger.error("Section summarization failed: %s", e)
            return {"success": False, "error": str(e)}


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
            # Plain generate, not generate_json: Ollama's JSON mode forces one
            # top-level object (a small model then emits a single bare triple),
            # and a list cut off at max_tokens fails to parse whole. Keeping
            # the text lets every complete triple in it survive.
            text = await self.client.generate(
                prompt=prompt,
                system=f"{self.system_prompt}\n\nRespond with valid JSON only.",
                temperature=0.1,
                max_tokens=3000,
            )
            return {"triples": _parse_triples(text), "success": True}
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


def _parse_triples(text: str) -> List[Dict[str, Any]]:
    """Triples from an extractor reply: ``{"triples": [...]}``, a bare list,
    or, when the reply doesn't parse (cut off, stray prose), every complete
    ``{"subject": ...}`` object in it."""
    from khonliang._json_utils import parse_llm_json

    try:
        result = parse_llm_json(text)
    except ValueError:
        result = None
    if isinstance(result, dict) and isinstance(result.get("triples"), list):
        return result["triples"]
    if isinstance(result, list):
        return result
    if isinstance(result, dict) and "subject" in result:
        return [result]
    decoder = json.JSONDecoder()
    found: List[Dict[str, Any]] = []
    pos = text.find("{")
    while pos != -1:
        try:
            obj, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            pos = text.find("{", pos + 1)
            continue
        if isinstance(obj, dict) and "subject" in obj:
            found.append(obj)
            pos = text.find("{", end)
        else:
            pos = text.find("{", pos + 1)
    return found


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
