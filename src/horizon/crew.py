"""The Horizon crew: six specialist agents that find AI startups for NVIDIA Inception.

The agents and tasks are declared in ``config/agents.yaml`` and
``config/tasks.yaml`` and run in order (sequential process):

    discovery -> qualification -> funding, leadership   -> validation
             \\-> market analysis --------------------------/

Around the agents, code does what prompts cannot guarantee: the tools record
every text they retrieve, each task answers with a typed model
(:mod:`horizon.outputs`), and each task's guardrail
(:class:`~horizon.guardrails.tasks.TaskGuardrails`) verifies the quotes and
applies the rules before the next agent sees the result.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from crewai import Agent, Crew, Process, Task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.llms.base_llm import BaseLLM
from crewai.project import CrewBase, agent, crew, task
from crewai.tasks.task_output import TaskOutput
from crewai.tools import BaseTool
from pydantic import BaseModel

from horizon.context import RunContext
from horizon.guardrails.tasks import GuardrailResult, TaskGuardrails
from horizon.outputs import (
    DiscoveryOutput,
    FundingOutput,
    LeadershipOutput,
    MarketOutput,
    QualificationOutput,
    ValidationOutput,
)
from horizon.tools._bridge import AsyncBridge, shared_bridge
from horizon.tools.fetch_base import Fetcher
from horizon.tools.fetch_page import FetchPageTool
from horizon.tools.search_base import SearchProvider
from horizon.tools.web_search import WebSearchTool

TaskCallback = Callable[[TaskOutput], Any]
Guardrail = Callable[[TaskOutput], GuardrailResult]


@CrewBase
class Horizon:
    """NVIDIA Inception AI Startup Discovery System: the crew of six specialists."""

    agents: list[BaseAgent]
    tasks: list[Task]
    agents_config: dict[str, Any]
    tasks_config: dict[str, Any]

    def __init__(
        self,
        ctx: RunContext,
        llm: BaseLLM | str,
        search: SearchProvider,
        fetcher: Fetcher,
        *,
        bridge: AsyncBridge | None = None,
    ) -> None:
        self.ctx = ctx
        self.llm = llm
        self.guardrails = TaskGuardrails(ctx)
        bridge = bridge or shared_bridge()
        self.web_search = WebSearchTool(search, ctx, bridge)
        self.fetch_page = FetchPageTool(fetcher, ctx, bridge)

    # =============================================================================
    # Agents
    # =============================================================================

    @agent
    def discovery_agent(self) -> Agent:
        """AI Startup Discovery Specialist"""
        return self._agent("discovery_agent", [self.web_search, self.fetch_page])

    @agent
    def qualification_agent(self) -> Agent:
        """AI Technology Assessment Analyst"""
        return self._agent("qualification_agent", [self.fetch_page, self.web_search])

    @agent
    def funding_intelligence_agent(self) -> Agent:
        """Investment Research Analyst"""
        return self._agent("funding_intelligence_agent", [self.web_search, self.fetch_page])

    @agent
    def leadership_scout_agent(self) -> Agent:
        """Technical Leadership Researcher"""
        return self._agent("leadership_scout_agent", [self.web_search, self.fetch_page])

    @agent
    def market_intelligence_agent(self) -> Agent:
        """Latin America AI Market Analyst"""
        return self._agent("market_intelligence_agent", [self.web_search, self.fetch_page])

    @agent
    def validation_agent(self) -> Agent:
        """Startup Data Validation Specialist. No tools: it judges the evidence the
        other agents collected, so it cannot bring in new, unverified material."""
        return self._agent("validation_agent", [])

    # =============================================================================
    # Tasks
    # =============================================================================

    @task
    def discovery_task(self) -> Task:
        """Discover AI startups in the target country"""
        return self._task("discovery_task", DiscoveryOutput, self.guardrails.discovery)

    @task
    def qualification_task(self) -> Task:
        """Analyze and qualify discovered startups"""
        return self._task("qualification_task", QualificationOutput, self.guardrails.qualification)

    @task
    def funding_research_task(self) -> Task:
        """Research funding information for qualified startups"""
        return self._task("funding_research_task", FundingOutput, self.guardrails.funding)

    @task
    def leadership_research_task(self) -> Task:
        """Research technical leadership for qualified startups"""
        return self._task("leadership_research_task", LeadershipOutput, self.guardrails.leadership)

    @task
    def market_analysis_task(self) -> Task:
        """Analyze market trends and ecosystem"""
        return self._task("market_analysis_task", MarketOutput, self.guardrails.market)

    @task
    def validation_and_scoring_task(self) -> Task:
        """Validate the evidence and rate each startup on the rubric"""
        return self._task(
            "validation_and_scoring_task", ValidationOutput, self.guardrails.validation
        )

    # =============================================================================
    # Crew
    # =============================================================================

    @crew
    def crew(self, task_callback: TaskCallback | None = None) -> Crew:
        """Creates the NVIDIA Inception Startup Discovery crew.

        ``task_callback`` runs after each task (after its guardrail); the runner
        uses it to time the tasks, meter spend and stop at the budget.
        """
        settings = self.ctx.config.crew
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            task_callback=task_callback,
            max_rpm=settings.max_rpm,
            verbose=settings.verbose,
        )

    # =============================================================================
    # Private helpers
    # =============================================================================

    def _agent(self, name: str, tools: list[BaseTool]) -> Agent:
        """An agent from its YAML persona, bounded by the run's crew settings."""
        settings = self.ctx.config.crew
        return Agent(
            config=self.agents_config[name],
            llm=self.llm,
            tools=tools,
            max_iter=settings.max_iter,
            max_rpm=settings.max_rpm,
            verbose=settings.verbose,
            allow_delegation=False,
        )

    def _task(self, name: str, output: type[BaseModel], guardrail: Guardrail) -> Task:
        """A task from YAML (description, agent, context) with its typed output and guardrail."""
        # description, expected_output and agent come from the YAML ``config``.
        return Task(  # type: ignore[call-arg]
            config=self.tasks_config[name],
            output_pydantic=output,
            guardrail=guardrail,
            guardrail_max_retries=self.ctx.config.crew.guardrail_max_retries,
        )
