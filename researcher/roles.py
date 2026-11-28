"""LLM distillation roles for research papers.

Three BaseRole subclasses:
  - SummarizerRole: structured paper summary
  - ExtractorRole: relationship triple extraction
  - AssessorRole: project applicability scoring

Summarization uses the configured ``models.summarizer`` for every paper,
truncating long inputs to 12,000 characters. It retries once on the same
model with constrained JSON. Only if both attempts fail and
``models.reviewer`` was explicitly configured does it try that model,
with a 16,000-character budget. Paper length never selects a model.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from khonliang.roles.base import BaseRole

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"

_SUMMARY_CONTEXT_LIMIT = 12_000
_ESCALATION_CONTEXT_LIMIT = 16_000


class SummarizerRole(BaseRole):
    """Produce a structured JSON summary with optional configured escalation."""

    def __init__(
        self,
        model_pool,
        domain_rules: Optional[str] = None,
        *,
        escalation_role: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(
            role="summarizer",
            model_pool=model_pool,
            system_prompt=_build_system_prompt("summarizer.md", domain_rules),
            **kwargs,
        )
        self._escalation_role = escalation_role

    async def handle(
        self, message: str, session_id: str = "", context: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        is_retry = bool(context and context.get("retry"))
        attempts = [(self.role, is_retry)]
        if not is_retry:
            attempts.append((self.role, True))
        if self._escalation_role is not None:
            attempts.append((self._escalation_role, True))

        client = self.client
        text = _clean_for_json(message[:_SUMMARY_CONTEXT_LIMIT])
        prompt = f"Summarize this research paper:\n\n{text}"
        for role, constrained in attempts:
            if role != self.role:
                escalation_client = self._model_pool.get_client(role)
                if escalation_client is client:
                    break  # Same configured model already had a constrained attempt.
                client = escalation_client
                logger.info("Escalating summarization to %s", client.model)
                if len(message) > _SUMMARY_CONTEXT_LIMIT:
                    text = _clean_for_json(message[:_ESCALATION_CONTEXT_LIMIT])
                    prompt = f"Summarize this research paper:\n\n{text}"
            model = client.model
            try:
                result = await client.generate_json(
                    prompt=prompt,
                    system=self.system_prompt,
                    temperature=0.2,
                    max_tokens=4000,
                    constrained=constrained,
                )
                if not result:
                    raise ValueError(f"Empty summary from {model}")
                return {"summary": result, "success": True, "model_used": model}
            except Exception as exc:
                logger.error("Summarization failed with %s: %s", model, exc)
                failure = {
                    "summary": None, "success": False, "error": str(exc), "model_used": model,
                }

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
    """Load a prompt file from the prompts/ directory."""
    path = PROMPTS_DIR / filename
    if path.exists():
        return path.read_text().strip()
    logger.warning("Prompt file not found: %s", path)
    return f"You are a research paper {filename.replace('.md', '')}."


def _build_system_prompt(filename: str, domain_rules: Optional[str]) -> str:
    """Load a role's base prompt and append optional domain rules."""
    base = _load_prompt(filename)
    if domain_rules:
        return f"{base}\n\n{domain_rules}"
    return base
