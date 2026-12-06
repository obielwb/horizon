"""Builders for RunResult fixtures with fictional companies (report, email and CLI tests)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal

from horizon.domain.models import (
    Assessment,
    Citation,
    Dimension,
    DimensionScore,
    FundingRound,
    Leader,
    MarketReport,
    Profile,
    RejectedCandidate,
    RelevanceVerdict,
    RunManifest,
    RunResult,
    ScoredStartup,
    StageMetrics,
    Startup,
    Tier,
)

Status = Literal["running", "success", "budget_exceeded", "failed"]
STARTED = datetime(2026, 11, 3, 14, 0, tzinfo=UTC)


def cite(url: str, quote: str, *, verified: bool = True) -> Citation:
    return Citation(url=url, quote=quote, verified=verified)


def scored_startup(
    name: str,
    *,
    domain: str,
    score: float,
    tier: Tier = "tier_1",
    rationale: str = "Trains its own vision models on proprietary data.",
    description: str = "Computer vision for crop monitoring.",
    citations: list[Citation] | None = None,
    red_flags: list[str] | None = None,
) -> ScoredStartup:
    home = f"https://{domain}/"
    about = f"https://{domain}/about"
    news = f"https://news.example.org/{domain.split('.')[0]}-seed"
    base_citations = citations if citations is not None else [cite(home, f"{name} builds AI")]
    return ScoredStartup(
        startup=Startup(
            id=domain,
            name=name,
            domain=domain,
            website=home,
            country="Brazil",
            description=description,
            citations=base_citations,
        ),
        verdict=RelevanceVerdict(
            is_ai_company=True,
            in_target_country=True,
            confidence=0.9,
            rationale="Builds ML products in São Paulo.",
            evidence=[cite(about, "headquartered in São Paulo")],
        ),
        profile=Profile(
            product_summary="Satellite and drone imagery analytics for farms.",
            ai_capabilities=["computer vision", "time-series forecasting"],
            gpu_workload_signals=["trains segmentation models on GPUs"],
            founded_year=2021,
            headquarters="São Paulo, Brazil",
            employee_range="11-50",
            funding_rounds=[
                FundingRound(
                    stage="Seed",
                    amount_usd=2_500_000,
                    date="2024",
                    investors=["Fictional Ventures"],
                    citation=cite(news, "raised US$2.5 million in a seed round"),
                )
            ],
            leaders=[Leader(name="Ana Souza", role="CTO", citation=cite(about, "Ana Souza, CTO"))],
            citations=[cite(home, f"{name} builds AI")],
        ),
        assessment=Assessment(
            scores=[
                DimensionScore(
                    dimension=d,
                    score=4 if d is Dimension.TECHNOLOGY_INNOVATION else 3,
                    rationale=rationale
                    if d is Dimension.TECHNOLOGY_INNOVATION
                    else "Some evidence.",
                    evidence_urls=[home] if d is Dimension.TECHNOLOGY_INNOVATION else [news],
                )
                for d in Dimension
            ],
            red_flags=red_flags if red_flags is not None else ["Revenue figures not disclosed."],
            summary="Strong technical team with an early commercial footprint.",
        ),
        weighted_score=score,
        confidence=0.8,
        tier=tier,
    )


def run_result(
    *,
    status: Status = "success",
    run_id: str = "20261103-brazil-abc123",
    startups: list[ScoredStartup] | None = None,
    error: str | None = None,
    market: MarketReport | None = None,
) -> RunResult:
    if startups is None:
        startups = [
            scored_startup("Cafezal Vision", domain="cafezal.example", score=62.0, tier="tier_2"),
            scored_startup("Pampa Robotics", domain="pampa.example", score=81.5),
        ]
    return RunResult(
        manifest=RunManifest(
            run_id=run_id,
            started_at=STARTED,
            finished_at=STARTED + timedelta(seconds=95),
            country="Brazil",
            model="gpt-4.1-mini",
            stages=[
                StageMetrics(name="discover", seconds=40, llm_calls=3, cost_usd=0.01),
                StageMetrics(name="score", seconds=50, llm_calls=4, cost_usd=0.0234),
            ],
            counts={"candidates": 5, "scored": len(startups), "rejected": 1},
            status=status,
            error=error,
        ),
        startups=startups,
        rejected=[
            RejectedCandidate(
                startup=Startup(
                    id="lojinha.example",
                    name="Lojinha Digital",
                    website="https://lojinha.example",
                ),
                reason="E-commerce agency; no AI product.",
            )
        ],
        market=market,
    )
