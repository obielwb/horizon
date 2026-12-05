"""The runner: crew inputs, metering, the budget cap and failure handling.

These run the real crew (CrewAI, tools, guardrails) with the scripted demo
agents, so they also check that the pieces fit together.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

import pytest

from horizon.config import RunConfig
from horizon.demo import DEMO_COUNTRY, build_demo, demo_responders
from horizon.domain.models import RunResult
from horizon.fake_llm import Responder, ScriptedLLM, Turn
from horizon.runner import crew_inputs, default_run_id, prompt_versions, run_crew

TASKS = [
    "discovery_task",
    "qualification_task",
    "funding_research_task",
    "leadership_research_task",
    "market_analysis_task",
    "validation_and_scoring_task",
]


def run(
    responders: dict[str, Responder] | None = None,
    *,
    usd_per_1k_tokens: float = 0.0,
    max_usd: float = float("inf"),
    config: RunConfig | None = None,
) -> tuple[RunResult, ScriptedLLM]:
    config = config or RunConfig()
    world = build_demo(config)
    llm = ScriptedLLM(responders or demo_responders(), usd_per_1k_tokens=usd_per_1k_tokens)
    result = run_crew(
        DEMO_COUNTRY,
        config=config,
        llm=llm,
        search=world.search,
        fetcher=world.fetcher,
        max_usd=max_usd,
        run_id="test-run",
    )
    return result, llm


def test_crew_inputs_fill_every_placeholder_in_the_prompts() -> None:
    from importlib.resources import files

    inputs = crew_inputs("Brazil", RunConfig(), today=datetime(2026, 12, 1, tzinfo=UTC))
    prompts = "".join(files("horizon.config").joinpath(n).read_text() for n in prompt_versions())
    placeholders = set(re.findall(r"\{(\w+)\}", prompts))

    assert placeholders <= set(inputs)
    assert inputs["current_year"] == "2026"
    assert "- startup de inteligência artificial Brasil" in inputs["search_hints"]


def test_default_run_id_and_prompt_versions() -> None:
    at = datetime(2026, 12, 1, 15, 30, tzinfo=UTC)
    assert default_run_id("Costa Rica", at) == "costa-rica-20261201T153000Z"
    versions = prompt_versions()
    assert set(versions) == {"agents.yaml", "tasks.yaml"}
    assert all(len(v) == 12 for v in versions.values())


def test_a_successful_run_records_one_stage_per_task() -> None:
    result, llm = run()
    manifest = result.manifest

    assert manifest.status == "success"
    assert manifest.run_id == "test-run"
    assert manifest.model == "scripted"
    assert [s.name for s in manifest.stages] == TASKS
    assert all(s.llm_calls >= 1 and s.prompt_tokens > 0 for s in manifest.stages)
    assert sum(s.llm_calls for s in manifest.stages) == len(llm.turns)
    assert manifest.counts["scored"] == len(result.startups) > 0
    assert manifest.counts["dropped_claims"] > 0


def test_run_costs_follow_the_models_price() -> None:
    result, _ = run(usd_per_1k_tokens=0.001)
    tokens = sum(s.prompt_tokens + s.completion_tokens for s in result.manifest.stages)
    assert result.manifest.total_cost_usd == pytest.approx(tokens / 1000 * 0.001)


def test_budget_blocks_the_next_llm_call() -> None:
    result, llm = run(usd_per_1k_tokens=1.0, max_usd=0.01)

    assert result.manifest.status == "budget_exceeded"
    assert result.manifest.error is not None
    assert "budget" in result.manifest.error
    assert len(llm.turns) == 1  # the first call spent it all; no second call was made
    assert result.startups == []


def test_budget_between_tasks_keeps_the_decisions_made_so_far() -> None:
    # Discovery + qualification cost about $0.05 at this price.
    result, _ = run(usd_per_1k_tokens=0.001, max_usd=0.05)

    assert result.manifest.status == "budget_exceeded"
    assert [s.name for s in result.manifest.stages] == TASKS[:2]
    reasons = {r.startup.name: r.reason for r in result.rejected}
    assert reasons["Caju Pagamentos (fictional)"].startswith("not an AI company")
    assert reasons["Aurora Vision AI (fictional)"] == (
        "accepted, but the run stopped before it was rated"
    )


def test_a_failing_model_is_recorded_not_raised() -> None:
    def down(turn: Turn) -> str:
        raise RuntimeError("model is down")

    result, _ = run(demo_responders() | {"qualification_task": down})

    assert result.manifest.status == "failed"
    assert result.manifest.error == "RuntimeError: model is down"
    assert [s.name for s in result.manifest.stages] == ["discovery_task"]


def test_runs_do_not_leak_budget_hooks() -> None:
    from crewai.hooks import get_before_llm_call_hooks

    before = len(get_before_llm_call_hooks())
    run(usd_per_1k_tokens=1.0, max_usd=0.01)
    assert len(get_before_llm_call_hooks()) == before
