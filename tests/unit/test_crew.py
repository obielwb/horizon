"""The crew's shape: six agents, their tools, and every task's output model and guardrail."""

from __future__ import annotations

import pytest
from crewai import Process

from horizon.context import RunContext
from horizon.crew import Horizon
from horizon.fake_llm import ScriptedLLM
from horizon.outputs import (
    DiscoveryOutput,
    FundingOutput,
    LeadershipOutput,
    MarketOutput,
    QualificationOutput,
    ValidationOutput,
)
from horizon.tools.fake_fetcher import FakeFetcher
from horizon.tools.fake_search import FakeSearch

EXPECTED = {
    # task name: (agent key in agents.yaml, output model, context tasks)
    "discovery_task": ("discovery_agent", DiscoveryOutput, []),
    "qualification_task": ("qualification_agent", QualificationOutput, ["discovery_task"]),
    "funding_research_task": ("funding_intelligence_agent", FundingOutput, ["qualification_task"]),
    "leadership_research_task": (
        "leadership_scout_agent",
        LeadershipOutput,
        ["qualification_task"],
    ),
    "market_analysis_task": ("market_intelligence_agent", MarketOutput, ["discovery_task"]),
    "validation_and_scoring_task": (
        "validation_agent",
        ValidationOutput,
        [
            "qualification_task",
            "funding_research_task",
            "leadership_research_task",
            "market_analysis_task",
        ],
    ),
}


@pytest.fixture
def horizon(ctx: RunContext) -> Horizon:
    return Horizon(ctx, ScriptedLLM({}), FakeSearch(), FakeFetcher())


def test_six_sequential_tasks_in_order(horizon: Horizon) -> None:
    crew = horizon.crew()
    assert crew.process == Process.sequential
    assert [t.name for t in crew.tasks] == list(EXPECTED)
    assert len(crew.agents) == 6


def test_every_task_has_its_agent_typed_output_guardrail_and_context(horizon: Horizon) -> None:
    crew = horizon.crew()
    for task in crew.tasks:
        agent_key, output, context = EXPECTED[str(task.name)]
        assert task.agent is not None
        assert task.agent.role == horizon.agents_config[agent_key]["role"]
        assert task.output_pydantic is output
        assert task.guardrail is not None
        assert task.guardrail_max_retries == horizon.ctx.config.crew.guardrail_max_retries
        given = task.context if isinstance(task.context, list) else []  # unset is a sentinel
        assert [t.name for t in given] == context


def test_agents_are_bounded_and_only_validation_has_no_tools(horizon: Horizon) -> None:
    crew = horizon.crew()
    tools = {str(a.role).strip(): sorted(t.name for t in a.tools or []) for a in crew.agents}
    for role, names in tools.items():
        if role == "Startup Data Validation Specialist":
            assert names == []
        else:
            assert names == ["fetch_page", "web_search"], role
    for agent in crew.agents:
        assert agent.max_iter == horizon.ctx.config.crew.max_iter
        assert agent.allow_delegation is False


def test_all_agents_share_the_run_tools(horizon: Horizon) -> None:
    """One tool instance per run, so search and fetch counts cover the whole crew."""
    crew = horizon.crew()
    searches = {id(t) for a in crew.agents for t in a.tools or [] if t.name == "web_search"}
    assert searches == {id(horizon.web_search)}
