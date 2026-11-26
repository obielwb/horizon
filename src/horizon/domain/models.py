"""Domain models shared by the crew, the guardrails, scoring and the reports.

Design rule: every factual claim that reaches a report carries at least one
:class:`Citation`. A citation is only trusted once a guardrail has
confirmed that its quote really appears in the retrieved text (``verified``).
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Model(BaseModel):
    """Base model: forbid unknown fields so LLM drift fails loudly."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- sources


class SourceKind(StrEnum):
    SEARCH = "search"  # snippet/content returned by the search provider
    PAGE = "page"  # full page text fetched and extracted by us


class Source(Model):
    """A piece of retrieved text that claims can be grounded against."""

    url: str
    title: str = ""
    text: str
    kind: SourceKind = SourceKind.SEARCH


class SearchResult(Model):
    url: str
    title: str
    content: str
    score: float = 0.0


class Page(Model):
    url: str
    title: str = ""
    text: str


# --------------------------------------------------------------------------- evidence


class Citation(Model):
    url: str = Field(description="URL of the source the quote was copied from.")
    quote: str = Field(
        description="Short verbatim excerpt (<= 300 chars) copied from the source that "
        "supports the claim. Never paraphrase."
    )
    verified: bool = Field(
        default=False,
        description="Set by the guardrails, never by the agents.",
    )


# --------------------------------------------------------------------------- discovery


class Candidate(Model):
    """A company mention found by the discovery agent, before resolution."""

    name: str
    website: str | None = None
    country: str | None = None
    description: str = ""
    evidence: list[Citation] = Field(default_factory=list)


class Startup(Model):
    """A resolved (deduplicated) company entity."""

    id: str = Field(description="Stable key: registered domain, or slug of the name.")
    name: str
    domain: str | None = None
    website: str | None = None
    country: str | None = None
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)


class RelevanceVerdict(Model):
    """The qualification verdict: is this an AI startup in the target country?"""

    is_ai_company: bool
    in_target_country: bool | None = Field(
        default=None, description="None when the evidence does not say."
    )
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence: list[Citation] = Field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.is_ai_company and self.in_target_country is not False


# --------------------------------------------------------------------------- research


class FundingRound(Model):
    stage: str | None = None
    amount_usd: float | None = None
    date: str | None = Field(default=None, description="ISO date or year, as stated.")
    investors: list[str] = Field(default_factory=list)
    citation: Citation


class Leader(Model):
    name: str
    role: str
    citation: Citation


class Profile(Model):
    """Enriched, evidence-backed company profile. Unknown fields stay empty."""

    product_summary: str | None = None
    ai_capabilities: list[str] = Field(default_factory=list)
    gpu_workload_signals: list[str] = Field(
        default_factory=list,
        description="Concrete hints of GPU-heavy work: training models, CV/video, "
        "LLM serving, simulation, CUDA mentions.",
    )
    founded_year: int | None = None
    headquarters: str | None = None
    employee_range: str | None = None
    funding_rounds: list[FundingRound] = Field(default_factory=list)
    leaders: list[Leader] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    missing_fields: list[str] = Field(
        default_factory=list, description="Fields the research could not support."
    )


# --------------------------------------------------------------------------- assessment


class Dimension(StrEnum):
    TECHNOLOGY_INNOVATION = "technology_innovation"
    MARKET_POTENTIAL = "market_potential"
    TEAM_STRENGTH = "team_strength"
    FUNDING_ATTRACTIVENESS = "funding_attractiveness"
    NVIDIA_ALIGNMENT = "nvidia_alignment"
    TRACTION = "traction"


class DimensionScore(Model):
    dimension: Dimension
    score: int = Field(ge=1, le=5, description="1 = weak/no evidence, 5 = exceptional.")
    rationale: str
    evidence_urls: list[str] = Field(default_factory=list)


class Assessment(Model):
    scores: list[DimensionScore]
    red_flags: list[str] = Field(default_factory=list)
    summary: str

    def score_for(self, dimension: Dimension) -> DimensionScore | None:
        return next((s for s in self.scores if s.dimension == dimension), None)


Tier = Literal["tier_1", "tier_2", "tier_3"]


class ScoredStartup(Model):
    startup: Startup
    verdict: RelevanceVerdict
    profile: Profile
    assessment: Assessment
    weighted_score: float = Field(ge=0.0, le=100.0)
    confidence: float = Field(ge=0.0, le=1.0)
    tier: Tier


class RejectedCandidate(Model):
    startup: Startup
    reason: str


# --------------------------------------------------------------------------- market


class MarketFinding(Model):
    claim: str
    citation: Citation


class MarketReport(Model):
    """Country-level ecosystem context from the market intelligence agent."""

    summary: str
    findings: list[MarketFinding] = Field(default_factory=list)


# --------------------------------------------------------------------------- run metadata


class StageMetrics(Model):
    name: str
    seconds: float = 0.0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0


class RunManifest(Model):
    run_id: str
    started_at: datetime
    finished_at: datetime | None = None
    country: str
    model: str
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    stages: list[StageMetrics] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    status: Literal["running", "success", "budget_exceeded", "failed"] = "running"
    error: str | None = None

    @property
    def total_cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.stages)

    @property
    def total_seconds(self) -> float:
        return sum(s.seconds for s in self.stages)


class RunResult(Model):
    manifest: RunManifest
    startups: list[ScoredStartup] = Field(default_factory=list)
    rejected: list[RejectedCandidate] = Field(default_factory=list)
    market: MarketReport | None = None
    sources: list[Source] = Field(default_factory=list)
