"""Structured outputs of the six crew tasks (``Task(output_pydantic=...)``).

Each agent must answer with one of these models instead of free text. The
task guardrails (:mod:`horizon.guardrails.tasks`) then verify the citations,
apply the rules that belong in code, and pass a cleaned copy to the next agent.
"""

from __future__ import annotations

from pydantic import Field

from horizon.domain.models import (
    Candidate,
    Citation,
    DimensionScore,
    FundingRound,
    Leader,
    MarketFinding,
    Model,
)

# --------------------------------------------------------------------------- 1. discovery


class DiscoveredStartup(Candidate):
    """A candidate startup. ``id`` and ``aliases`` are filled by the discovery
    guardrail (registered domain or name slug; other spellings merged into this
    entity); agents leave them empty."""

    id: str = ""
    aliases: list[str] = Field(default_factory=list)


class DiscoveryOutput(Model):
    startups: list[DiscoveredStartup] = Field(default_factory=list)


# --------------------------------------------------------------------------- 2. qualification


class Qualification(Model):
    """One startup's relevance verdict and technical profile. ``name`` and
    ``website`` are copied in by the qualification guardrail, so the funding and
    leadership agents (whose only context is this output) know whom to research."""

    startup_id: str = Field(description="The id given in the discovery output.")
    name: str = Field(default="", description="Filled in by code; leave empty.")
    website: str | None = Field(default=None, description="Filled in by code; leave empty.")
    is_ai_company: bool
    in_target_country: bool | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    product_summary: str | None = None
    ai_capabilities: list[str] = Field(default_factory=list)
    gpu_workload_signals: list[str] = Field(default_factory=list)
    nvidia_alignment_notes: str = ""
    evidence: list[Citation] = Field(default_factory=list)


class QualificationOutput(Model):
    qualifications: list[Qualification] = Field(default_factory=list)


# --------------------------------------------------------------------------- 3. funding


class CompanyFunding(Model):
    startup_id: str
    rounds: list[FundingRound] = Field(default_factory=list)
    notable_investors: list[str] = Field(default_factory=list)
    notes: str = ""


class FundingOutput(Model):
    companies: list[CompanyFunding] = Field(default_factory=list)


# --------------------------------------------------------------------------- 4. leadership


class CompanyLeadership(Model):
    startup_id: str
    leaders: list[Leader] = Field(default_factory=list)
    founded_year: int | None = None
    headquarters: str | None = None
    employee_range: str | None = None
    evidence: list[Citation] = Field(
        default_factory=list, description="Citations for founded_year/headquarters/employees."
    )


class LeadershipOutput(Model):
    companies: list[CompanyLeadership] = Field(default_factory=list)


# --------------------------------------------------------------------------- 5. market


class MarketOutput(Model):
    summary: str
    findings: list[MarketFinding] = Field(default_factory=list)


# --------------------------------------------------------------------------- 6. validation


class StartupValidation(Model):
    startup_id: str
    scores: list[DimensionScore]
    red_flags: list[str] = Field(default_factory=list)
    data_gaps: list[str] = Field(default_factory=list)
    summary: str


class ValidationOutput(Model):
    validations: list[StartupValidation] = Field(default_factory=list)
