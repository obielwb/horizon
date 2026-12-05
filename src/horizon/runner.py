"""Run the crew for one country and turn its typed outputs into a :class:`RunResult`.

The crew does the research; this module does the bookkeeping around it:

* the inputs the YAML templates expect (``{country}``, ``{search_hints}``...),
* per-task metrics (time, LLM calls, tokens, USD) and the budget cap, checked
  after every tool call and every task,
* the final assembly: the guardrails have already verified the quotes and
  recorded which startups were accepted, so here code only merges the
  specialists' outputs into one profile per startup and scores it
  (:mod:`horizon.scoring`). The agents never compute a score or a tier.

:func:`run_crew` never raises for a failed run: the outcome is in
``manifest.status``, and the CLI chooses the exit code.
"""

from __future__ import annotations

import hashlib
import math
import time
import traceback
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.resources import files
from typing import Any, Literal, TypeVar

import structlog
from crewai.hooks import register_before_llm_call_hook, unregister_before_llm_call_hook
from crewai.llms.base_llm import BaseLLM
from crewai.tasks.task_output import TaskOutput
from pydantic import BaseModel

from horizon.config import RunConfig
from horizon.context import RunContext
from horizon.crew import Horizon
from horizon.domain.models import (
    Assessment,
    Citation,
    MarketReport,
    Profile,
    RejectedCandidate,
    RunManifest,
    RunResult,
    ScoredStartup,
    Source,
    StageMetrics,
)
from horizon.guardrails.grounding import PROFILE_FACT_FIELDS, is_filled
from horizon.llm import cost_usd, model_name
from horizon.outputs import (
    CompanyFunding,
    CompanyLeadership,
    FundingOutput,
    LeadershipOutput,
    MarketOutput,
    Qualification,
    QualificationOutput,
    StartupValidation,
    ValidationOutput,
)
from horizon.scoring import score_startup
from horizon.search_hints import plan_queries
from horizon.tools.fetch_base import Fetcher
from horizon.tools.search_base import SearchProvider

log = structlog.get_logger(__name__)

# The meter's bound methods are the crew's callbacks; CrewAI warns that they
# cannot be checkpointed. Horizon does not resume crews from checkpoints.
warnings.filterwarnings("ignore", message="A method callback cannot be saved in a checkpoint")

RunStatus = Literal["success", "budget_exceeded", "failed"]
OutT = TypeVar("OutT", bound=BaseModel)
PROMPT_FILES = ("agents.yaml", "tasks.yaml")


class BudgetExceededError(RuntimeError):
    """The crew's spend reached ``max_usd``; the run stops at the next checkpoint."""


def default_run_id(country: str, started_at: datetime) -> str:
    return f"{'-'.join(country.lower().split())}-{started_at:%Y%m%dT%H%M%SZ}"


def prompt_versions() -> dict[str, str]:
    """A short content hash of each prompt file, so runs can be compared by prompt."""
    config = files("horizon.config")
    return {
        name: hashlib.sha256(config.joinpath(name).read_bytes()).hexdigest()[:12]
        for name in PROMPT_FILES
    }


def crew_inputs(
    country: str, config: RunConfig, *, today: datetime | None = None
) -> dict[str, str]:
    """The values interpolated into ``agents.yaml`` and ``tasks.yaml``."""
    hints = plan_queries(country, config)
    return {
        "country": country,
        "current_year": str((today or datetime.now(UTC)).year),
        "specific_ventures": ", ".join(config.vcs)
        or "the main venture capital firms in the region",
        "target_technologies": ", ".join(config.technologies),
        "target_sectors": ", ".join(config.sectors),
        "funding_stages": ", ".join(config.funding_stages),
        "max_startups": str(config.max_startups),
        "search_hints": "\n".join(f"- {q}" for q in hints),
    }


# --------------------------------------------------------------------------- metering


@dataclass
class Meter:
    """Per-task metrics and the budget cap.

    CrewAI accumulates token usage on the LLM object; the meter turns the
    difference between two task callbacks into one task's :class:`StageMetrics`.
    The budget is enforced before every LLM call (a CrewAI ``before_llm_call``
    hook that blocks the call) and again after every task.
    """

    llm: BaseLLM | str
    max_usd: float = math.inf
    stages: list[StageMetrics] = field(default_factory=list)
    outputs: dict[str, BaseModel] = field(default_factory=dict)
    exceeded: str | None = None
    _mark: tuple[float, int, int, int] = (0.0, 0, 0, 0)

    def start(self) -> None:
        self._mark = (time.perf_counter(), *self._usage())

    def _usage(self) -> tuple[int, int, int]:
        if isinstance(self.llm, str):
            return 0, 0, 0
        usage = self.llm.get_token_usage_summary()
        return usage.successful_requests, usage.prompt_tokens, usage.completion_tokens

    @property
    def spent_usd(self) -> float:
        """Everything spent so far, including the task still running."""
        _, prompt, completion = self._usage()
        return cost_usd(self.llm, prompt, completion)

    def over_budget(self) -> bool:
        """True (and the reason recorded) once the spend reaches ``max_usd``."""
        spent = self.spent_usd
        if spent >= self.max_usd and self.exceeded is None:
            self.exceeded = f"spent ${spent:.4f} of the ${self.max_usd:.2f} budget"
        return self.exceeded is not None

    def check_budget(self) -> None:
        if self.over_budget():
            raise BudgetExceededError(self.exceeded)

    def before_llm_call(self, _context: Any) -> bool | None:
        """CrewAI hook: returning False blocks the call, which ends the run."""
        return False if self.over_budget() else None

    def on_task(self, output: TaskOutput) -> None:
        """After each task (and its guardrail): record metrics and the cleaned output."""
        started, calls0, prompt0, completion0 = self._mark
        calls, prompt, completion = self._usage()
        name = output.name or f"task_{len(self.stages) + 1}"
        self.stages.append(
            StageMetrics(
                name=name,
                seconds=round(time.perf_counter() - started, 3),
                llm_calls=calls - calls0,
                prompt_tokens=prompt - prompt0,
                completion_tokens=completion - completion0,
                cost_usd=cost_usd(self.llm, prompt - prompt0, completion - completion0),
            )
        )
        if output.pydantic is not None:
            self.outputs[name] = output.pydantic
        log.info("crew.task_done", task=name, seconds=self.stages[-1].seconds)
        self.start()
        self.check_budget()

    def output(self, name: str, model: type[OutT]) -> OutT | None:
        value = self.outputs.get(name)
        return value if isinstance(value, model) else None


# --------------------------------------------------------------------------- assembly


def _profile(
    q: Qualification,
    funding: CompanyFunding | None,
    leadership: CompanyLeadership | None,
    validation: StartupValidation | None,
) -> Profile:
    """One evidence-backed profile from the qualification, funding and leadership work."""
    profile = Profile(
        product_summary=q.product_summary,
        ai_capabilities=q.ai_capabilities,
        gpu_workload_signals=q.gpu_workload_signals,
        funding_rounds=funding.rounds if funding else [],
        leaders=leadership.leaders if leadership else [],
        founded_year=leadership.founded_year if leadership else None,
        headquarters=leadership.headquarters if leadership else None,
        employee_range=leadership.employee_range if leadership else None,
        citations=[*q.evidence, *(leadership.evidence if leadership else [])],
    )
    missing = [name for name in PROFILE_FACT_FIELDS if not is_filled(getattr(profile, name))]
    gaps = validation.data_gaps if validation else []
    return profile.model_copy(update={"missing_fields": [*missing, *gaps]})


def _by_id(items: Iterable[Any]) -> dict[str, Any]:
    return {item.startup_id: item for item in items}


def _score(ctx: RunContext, meter: Meter) -> tuple[list[ScoredStartup], list[RejectedCandidate]]:
    """Score every accepted startup the validation agent rated.

    Accepted startups left without ratings (the run stopped first) are
    reported as rejected with that reason instead of silently disappearing.
    """
    quals = meter.output("qualification_task", QualificationOutput)
    funding = meter.output("funding_research_task", FundingOutput)
    leadership = meter.output("leadership_research_task", LeadershipOutput)
    validation = meter.output("validation_and_scoring_task", ValidationOutput)

    qualified = _by_id(quals.qualifications) if quals else {}
    funded = _by_id(funding.companies) if funding else {}
    led = _by_id(leadership.companies) if leadership else {}
    validated = _by_id(validation.validations) if validation else {}

    scored: list[ScoredStartup] = []
    unscored: list[RejectedCandidate] = []
    for startup_id in ctx.accepted:
        startup = ctx.startups[startup_id]
        rated: StartupValidation | None = validated.get(startup_id)
        q: Qualification | None = qualified.get(startup_id)
        if rated is None or q is None:
            unscored.append(
                RejectedCandidate(
                    startup=startup, reason="accepted, but the run stopped before it was rated"
                )
            )
            continue
        profile = _profile(q, funded.get(startup_id), led.get(startup_id), rated)
        assessment = Assessment(
            scores=rated.scores, red_flags=rated.red_flags, summary=rated.summary
        )
        scored.append(
            score_startup(
                startup, ctx.verdicts[startup_id], profile, assessment, ctx.config.scoring
            )
        )
    return scored, unscored


def _market(meter: Meter) -> MarketReport | None:
    market = meter.output("market_analysis_task", MarketOutput)
    return MarketReport(summary=market.summary, findings=market.findings) if market else None


def _cited_sources(
    scored: Iterable[ScoredStartup],
    rejected: Iterable[RejectedCandidate],
    market: MarketReport | None,
    ctx: RunContext,
) -> list[Source]:
    """Only the sources some reported claim points to, sorted by URL.

    The store also holds every search result and page the crew read, mostly
    irrelevant; keeping the cited ones lets a reader check every quote offline.
    """
    citations: list[Citation] = []
    urls: list[str] = []
    for item in scored:
        p = item.profile
        citations += [
            *item.startup.citations,
            *item.verdict.evidence,
            *p.citations,
            *(r.citation for r in p.funding_rounds),
            *(leader.citation for leader in p.leaders),
        ]
        urls += [u for s in item.assessment.scores for u in s.evidence_urls]
    citations += [c for r in rejected for c in r.startup.citations]
    if market:
        citations += [f.citation for f in market.findings]
    urls += [c.url for c in citations]
    found = {source.url: source for url in urls if (source := ctx.sources.get(url)) is not None}
    return [found[url] for url in sorted(found)]


# --------------------------------------------------------------------------- entry point


def run_crew(
    country: str,
    *,
    config: RunConfig,
    llm: BaseLLM | str,
    search: SearchProvider,
    fetcher: Fetcher,
    max_usd: float = math.inf,
    run_id: str | None = None,
) -> RunResult:
    """Discover, verify and score AI startups in ``country`` with the six-agent crew.

    Never raises for a failed run: the outcome is in ``manifest.status``
    (``success``; ``budget_exceeded`` with whatever was rated before the stop;
    or ``failed`` with the error recorded).
    """
    started_at = datetime.now(UTC)
    run_id = run_id or default_run_id(country, started_at)
    ctx = RunContext(country=country, config=config)
    meter = Meter(llm=llm, max_usd=max_usd)
    horizon = Horizon(ctx, llm, search, fetcher)
    status: RunStatus = "success"
    error: str | None = None

    with structlog.contextvars.bound_contextvars(run_id=run_id):
        log.info("run.started", country=country, model=model_name(llm))
        register_before_llm_call_hook(meter.before_llm_call)
        try:
            crew = horizon.crew(task_callback=meter.on_task)
            meter.start()
            crew.kickoff(inputs=crew_inputs(country, config, today=started_at))
        except Exception as exc:
            if meter.exceeded:
                log.warning("run.budget_exceeded", error=meter.exceeded)
                status, error = "budget_exceeded", meter.exceeded
            else:
                # A pre-formatted traceback renders fast with any structlog setup;
                # exc_info would make the default renderer walk every local variable.
                log.error("run.failed", exception=traceback.format_exc())
                status, error = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            unregister_before_llm_call_hook(meter.before_llm_call)

        scored, unscored = _score(ctx, meter)
        startups = sorted(scored, key=lambda s: (-s.weighted_score, s.startup.name))
        rejected = sorted([*ctx.rejected, *unscored], key=lambda r: r.startup.id)
        market = _market(meter)
        manifest = RunManifest(
            run_id=run_id,
            started_at=started_at,
            finished_at=datetime.now(UTC),
            country=country,
            model=model_name(llm),
            prompt_versions=prompt_versions(),
            stages=meter.stages,
            counts={
                "search_calls": horizon.web_search.calls,
                "page_fetches": horizon.fetch_page.calls,
                "sources": len(ctx.sources),
                "candidates": len(ctx.startups),
                "accepted": len(ctx.accepted),
                "rejected": len(rejected),
                "scored": len(startups),
                "market_findings": len(market.findings) if market else 0,
                "dropped_claims": ctx.stats.total,
            },
            status=status,
            error=error,
        )
        log.info("run.finished", status=status, scored=len(startups), rejected=len(rejected))
    return RunResult(
        manifest=manifest,
        startups=startups,
        rejected=rejected,
        market=market,
        sources=_cited_sources(startups, rejected, market, ctx),
    )
