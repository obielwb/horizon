"""The model every agent uses, and what its calls cost.

CrewAI's ``LLM`` picks the client from the model id (OpenAI models use the
native OpenAI SDK). Horizon only fixes the settings that make runs
comparable: one model for the whole crew, temperature 0 by default, and a
per-request timeout. Costs come from LiteLLM's public price table, so the run
manifest and the budget cap work with any priced model.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import structlog
from crewai import LLM
from crewai.llms.base_llm import BaseLLM

from horizon.settings import Settings

log = structlog.get_logger(__name__)


@runtime_checkable
class PricedLLM(Protocol):
    """A model that knows its own price (the scripted demo model does)."""

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float: ...


def build_llm(settings: Settings) -> BaseLLM:
    """The crew's model, from ``HORIZON_MODEL``, ``HORIZON_TEMPERATURE`` and the timeout."""
    return LLM(
        model=settings.model,
        temperature=settings.temperature,
        timeout=settings.llm_timeout_s,
    )


def model_name(llm: BaseLLM | str) -> str:
    return llm if isinstance(llm, str) else str(llm.model)


def cost_usd(llm: BaseLLM | str, prompt_tokens: int, completion_tokens: int) -> float:
    """USD cost of ``prompt_tokens`` + ``completion_tokens`` on ``llm``.

    Unknown models cost 0 and log a warning once per call site, rather than
    failing a run whose research is otherwise fine.
    """
    if isinstance(llm, PricedLLM):
        return llm.cost_usd(prompt_tokens, completion_tokens)
    if not prompt_tokens and not completion_tokens:
        return 0.0
    try:
        import litellm

        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model_name(llm),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    except Exception as exc:  # model missing from the price table
        log.warning("llm.unknown_price", model=model_name(llm), error=repr(exc))
        return 0.0
    return float(prompt_cost) + float(completion_cost)
