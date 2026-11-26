"""Run configuration: what to research and how to score it.

Loaded from a TOML file (``horizon.toml``; see ``horizon.example.toml``) and
overridable from the CLI. Kept separate from secrets in :mod:`horizon.settings`.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from horizon.domain.models import Dimension

DEFAULT_WEIGHTS: dict[Dimension, float] = {
    Dimension.TECHNOLOGY_INNOVATION: 0.25,
    Dimension.MARKET_POTENTIAL: 0.20,
    Dimension.TEAM_STRENGTH: 0.15,
    Dimension.FUNDING_ATTRACTIVENESS: 0.15,
    Dimension.NVIDIA_ALIGNMENT: 0.15,
    Dimension.TRACTION: 0.10,
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchConfig(_Strict):
    queries_per_country: int = Field(default=8, ge=1, le=30)
    results_per_query: int = Field(default=8, ge=1, le=20)


class ToolsConfig(_Strict):
    max_page_chars: int = Field(default=12_000, ge=1_000, description="Page text kept per fetch.")


class CrewConfig(_Strict):
    """Bounds on the crew's autonomy and cost."""

    max_iter: int = Field(default=8, ge=1, le=30, description="Max reasoning steps per agent task.")
    max_rpm: int | None = Field(default=None, ge=1, description="Requests per minute cap.")
    guardrail_max_retries: int = Field(default=2, ge=0, le=5)
    verbose: bool = False


class ScoringConfig(_Strict):
    weights: dict[Dimension, float] = Field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    tier_1_min: float = Field(default=70.0, ge=0, le=100)
    tier_2_min: float = Field(default=50.0, ge=0, le=100)
    min_relevance_confidence: float = Field(default=0.6, ge=0, le=1)

    @model_validator(mode="after")
    def _check(self) -> ScoringConfig:
        missing = set(Dimension) - set(self.weights)
        if missing:
            raise ValueError(f"missing weights for: {sorted(m.value for m in missing)}")
        total = sum(self.weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"scoring weights must sum to 1.0, got {total:.3f}")
        if self.tier_2_min > self.tier_1_min:
            raise ValueError("tier_2_min must be <= tier_1_min")
        return self


class RunConfig(_Strict):
    countries: list[str] = Field(default_factory=lambda: ["Brazil"], min_length=1)
    vcs: list[str] = Field(
        default_factory=lambda: ["Kaszek", "Monashees", "MAYA Capital", "ALLVP", "QED Investors"]
    )
    technologies: list[str] = Field(
        default_factory=lambda: [
            "Machine Learning",
            "Deep Learning",
            "Computer Vision",
            "Natural Language Processing",
            "Generative AI",
            "LLMs",
            "Speech Recognition",
            "Robotics",
            "MLOps",
        ]
    )
    funding_stages: list[str] = Field(
        default_factory=lambda: ["Seed", "Series A", "Series B", "Series C", "Growth"]
    )
    sectors: list[str] = Field(
        default_factory=lambda: ["FinTech", "HealthTech", "AgTech", "Retail", "Industry"]
    )
    max_startups: int = Field(default=15, ge=1, le=100)
    recipients: list[str] = Field(default_factory=list)
    search: SearchConfig = Field(default_factory=SearchConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    crew: CrewConfig = Field(default_factory=CrewConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)


def load_config(path: Path | None) -> RunConfig:
    """Load a RunConfig from TOML. Missing file → defaults."""
    if path is None or not path.exists():
        return RunConfig()
    with path.open("rb") as f:
        data = tomllib.load(f)
    return RunConfig.model_validate(data)
