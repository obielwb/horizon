"""The task guardrails are where code overrules the agents, so each rule is tested here."""

from __future__ import annotations

from typing import Any

import pytest

from horizon.context import RunContext
from horizon.domain.models import Dimension
from horizon.guardrails.tasks import NO_EVIDENCE, TaskGuardrails, parse_output
from horizon.outputs import (
    DiscoveryOutput,
    FundingOutput,
    LeadershipOutput,
    MarketOutput,
    QualificationOutput,
    ValidationOutput,
)
from tests.conftest import page_source, task_output

NEWS = "https://news.example/ai-startups"
AURORA = "https://aurora.example"
CAJU = "https://caju.example"
NEWS_TEXT = (
    "Aurora Vision uses computer vision to monitor crops across Brazil. "
    "Aurora Vision raised US$ 12 million in a Series A led by Pampa Ventures in 2025. "
    "Caju Pay offers payment links for small shops in Recife."
)
AURORA_TEXT = (
    "Aurora Vision was founded in 2019 and is headquartered in Campinas, Brazil. "
    "Marina Okada, co-founder and CEO, previously led data science teams. "
    "We train our own deep learning models on NVIDIA GPU clusters."
)
CAJU_TEXT = "Caju Pay offers instant payment links and card machines for small shops."


def cite(quote: str, url: str = NEWS) -> dict[str, str]:
    return {"url": url, "quote": quote}


@pytest.fixture
def guards(ctx: RunContext) -> TaskGuardrails:
    for url, text in ((NEWS, NEWS_TEXT), (AURORA, AURORA_TEXT), (CAJU, CAJU_TEXT)):
        ctx.sources.add(page_source(url, text))
    return TaskGuardrails(ctx)


def run(guard: Any, answer: Any) -> tuple[bool, Any]:
    passed, value = guard(task_output(answer))
    return passed, value


def discover(guards: TaskGuardrails) -> DiscoveryOutput:
    passed, value = run(
        guards.discovery,
        {
            "startups": [
                {
                    "name": "Aurora Vision",
                    "website": AURORA,
                    "evidence": [cite("uses computer vision to monitor crops across Brazil")],
                },
                {
                    "name": "Caju Pay",
                    "website": CAJU,
                    "evidence": [cite("payment links for small shops")],
                },
            ]
        },
    )
    assert passed
    return value


# --------------------------------------------------------------------------- parsing


def test_parse_output_reads_json_wrapped_in_prose() -> None:
    raw = 'Here you go:\n{"summary": "s", "findings": []}\nDone.'
    parsed = parse_output(task_output(raw), MarketOutput)
    assert isinstance(parsed, MarketOutput)


def test_parse_output_explains_invalid_answers() -> None:
    feedback = parse_output(task_output('{"findings": []}'), MarketOutput)
    assert isinstance(feedback, str)
    assert "MarketOutput" in feedback
    assert "summary" in feedback


# --------------------------------------------------------------------------- discovery


def test_discovery_drops_unverified_quotes_and_unsupported_companies(
    guards: TaskGuardrails, ctx: RunContext
) -> None:
    passed, value = run(
        guards.discovery,
        {
            "startups": [
                {
                    "name": "Aurora Vision",
                    "website": AURORA,
                    "evidence": [
                        cite("uses computer vision to monitor crops across Brazil"),
                        cite("Aurora Vision raised US$ 120 million in a Series A"),  # inflated
                    ],
                },
                {"name": "Jaguar Quantum", "evidence": [cite("the fastest-growing AI startup")]},
            ]
        },
    )

    assert passed
    assert [s.name for s in value.startups] == ["Aurora Vision"]
    (kept,) = value.startups
    assert kept.id == "aurora.example"
    assert [c.verified for c in kept.evidence] == [True]
    assert ctx.stats.dropped_claims == {"discovery_task": 2}
    assert set(ctx.startups) == {"aurora.example"}


def test_discovery_merges_duplicates_into_one_id(guards: TaskGuardrails) -> None:
    passed, value = run(
        guards.discovery,
        {
            "startups": [
                {
                    "name": "Aurora Vision",
                    "website": AURORA,
                    "evidence": [cite("monitor crops across Brazil")],
                },
                {
                    "name": "Aurora Vision Inc",
                    "website": AURORA + "/about",
                    "evidence": [cite("founded in 2019 and is headquartered in Campinas", AURORA)],
                },
            ]
        },
    )
    assert passed
    (merged,) = value.startups
    assert len(merged.evidence) == 2


@pytest.mark.parametrize(
    ("answer", "hint"),
    [
        ({"startups": []}, "no startups"),
        (
            {"startups": [{"name": "Ghost", "evidence": [cite("never on any page at all")]}]},
            "quote",
        ),
        ("not json at all", "valid DiscoveryOutput"),
    ],
)
def test_discovery_asks_for_a_retry(guards: TaskGuardrails, answer: Any, hint: str) -> None:
    passed, feedback = run(guards.discovery, answer)
    assert not passed
    assert hint in feedback


def test_discovery_keeps_at_most_twice_the_cap(guards: TaskGuardrails, ctx: RunContext) -> None:
    ctx.config = ctx.config.model_copy(update={"max_startups": 1})
    passed, value = run(
        guards.discovery,
        {
            "startups": [
                {"name": f"Company {i}", "evidence": [cite("payment links for small shops")]}
                for i in "ABC"
            ]
        },
    )
    assert passed
    assert len(value.startups) == 2


# --------------------------------------------------------------------------- qualification


def qualification(startup_id: str, **kw: Any) -> dict[str, Any]:
    return {
        "startup_id": startup_id,
        "is_ai_company": True,
        "in_target_country": True,
        "confidence": 0.9,
        "rationale": "Computer vision product.",
        "evidence": [cite("uses computer vision to monitor crops across Brazil")],
    } | kw


def test_qualification_applies_the_acceptance_rule(guards: TaskGuardrails, ctx: RunContext) -> None:
    discover(guards)
    passed, value = run(
        guards.qualification,
        {
            "qualifications": [
                qualification("aurora.example"),
                qualification(
                    "caju.example",
                    is_ai_company=False,
                    rationale="Payments.",
                    evidence=[cite("payment links for small shops")],
                ),
            ]
        },
    )

    assert passed
    assert isinstance(value, QualificationOutput)
    assert [q.startup_id for q in value.qualifications] == ["aurora.example"]
    assert value.qualifications[0].name == "Aurora Vision"
    assert value.qualifications[0].website == AURORA
    assert ctx.accepted == ["aurora.example"]
    assert [(r.startup.id, r.reason) for r in ctx.rejected] == [
        ("caju.example", "not an AI company: Payments.")
    ]
    assert ctx.startups["aurora.example"].country == "Brazil"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"in_target_country": False, "rationale": "Based in Chile."}, "not based in Brazil"),
        ({"confidence": 0.3}, "below the 0.60 minimum"),
        ({"evidence": [cite("an invented sentence about Aurora")]}, "no verified evidence"),
    ],
)
def test_qualification_rejects_with_a_reason(
    guards: TaskGuardrails, ctx: RunContext, overrides: dict[str, Any], reason: str
) -> None:
    discover(guards)
    run(
        guards.qualification,
        {
            "qualifications": [
                qualification("aurora.example", **overrides),
                qualification("caju.example", evidence=[cite("payment links for small shops")]),
            ]
        },
    )
    rejected = {r.startup.id: r.reason for r in ctx.rejected}
    assert reason in rejected["aurora.example"]


def test_qualification_ignores_unknown_ids_and_caps_by_confidence(
    guards: TaskGuardrails, ctx: RunContext
) -> None:
    discover(guards)
    ctx.config = ctx.config.model_copy(update={"max_startups": 1})
    run(
        guards.qualification,
        {
            "qualifications": [
                qualification("invented.example"),
                qualification(
                    "caju.example", confidence=0.7, evidence=[cite("payment links for small shops")]
                ),
                qualification("aurora.example", confidence=0.95),
            ]
        },
    )
    assert ctx.accepted == ["aurora.example"]
    assert {r.startup.id: r.reason for r in ctx.rejected} == {
        "caju.example": "over the cap of 1 startups per run"
    }


def test_qualification_reports_startups_it_skipped(guards: TaskGuardrails, ctx: RunContext) -> None:
    discover(guards)
    run(guards.qualification, {"qualifications": [qualification("aurora.example")]})
    assert [(r.startup.id, r.reason) for r in ctx.rejected] == [
        ("caju.example", "not assessed by the qualification agent")
    ]


def test_qualification_retries_without_known_ids(guards: TaskGuardrails) -> None:
    discover(guards)
    passed, feedback = run(guards.qualification, {"qualifications": [qualification("other")]})
    assert not passed
    assert "aurora.example" in feedback


# --------------------------------------------------------------------------- funding & leadership


def accept_aurora(guards: TaskGuardrails) -> None:
    discover(guards)
    run(guards.qualification, {"qualifications": [qualification("aurora.example")]})


def test_funding_drops_invented_rounds_and_unquoted_investors(
    guards: TaskGuardrails, ctx: RunContext
) -> None:
    accept_aurora(guards)
    real = "Aurora Vision raised US$ 12 million in a Series A led by Pampa Ventures in 2025."
    passed, value = run(
        guards.funding,
        {
            "companies": [
                {
                    "startup_id": "aurora.example",
                    "rounds": [
                        {"stage": "Series A", "amount_usd": 12e6, "citation": cite(real)},
                        {
                            "stage": "Series B",
                            "amount_usd": 3e7,
                            "citation": cite("closed a US$ 30 million Series B"),
                        },
                    ],
                    "notable_investors": ["Pampa Ventures", "Global Growth Fund"],
                },
                {
                    "startup_id": "caju.example",
                    "rounds": [{"stage": "Seed", "citation": cite(real)}],
                },
            ]
        },
    )
    assert passed
    assert isinstance(value, FundingOutput)
    (company,) = value.companies  # caju was not accepted
    assert [r.stage for r in company.rounds] == ["Series A"]
    assert company.notable_investors == ["Pampa Ventures"]
    assert ctx.stats.dropped_claims["funding_research_task"] == 2


def test_funding_retries_when_every_round_fails(guards: TaskGuardrails) -> None:
    accept_aurora(guards)
    passed, feedback = run(
        guards.funding,
        {
            "companies": [
                {
                    "startup_id": "aurora.example",
                    "rounds": [{"citation": cite("raised a fortune in 2030")}],
                }
            ]
        },
    )
    assert not passed
    assert "funding rounds" in feedback


def test_funding_accepts_no_rounds(guards: TaskGuardrails) -> None:
    accept_aurora(guards)
    passed, value = run(guards.funding, {"companies": [{"startup_id": "aurora.example"}]})
    assert passed
    assert value.companies[0].rounds == []


def test_leadership_keeps_quoted_leaders_and_clears_unbacked_facts(
    guards: TaskGuardrails, ctx: RunContext
) -> None:
    accept_aurora(guards)
    passed, value = run(
        guards.leadership,
        {
            "companies": [
                {
                    "startup_id": "aurora.example",
                    "leaders": [
                        {
                            "name": "Marina Okada",
                            "role": "CEO",
                            "citation": cite("Marina Okada, co-founder and CEO", AURORA),
                        },
                        {
                            "name": "Rafael Lins",
                            "role": "CTO",
                            "citation": cite(
                                "Rafael Lins is the CTO and a famous researcher", AURORA
                            ),
                        },
                    ],
                    "founded_year": 2019,
                    "headquarters": "Campinas",
                    "employee_range": "500+",
                    "evidence": [cite("our team of 500 engineers in Campinas", AURORA)],
                }
            ]
        },
    )
    assert passed
    assert isinstance(value, LeadershipOutput)
    (company,) = value.companies
    assert [leader.name for leader in company.leaders] == ["Marina Okada"]
    assert (company.founded_year, company.headquarters, company.employee_range) == (
        None,
        None,
        None,
    )
    # one leader + one evidence quote + three cleared facts
    assert ctx.stats.dropped_claims["leadership_research_task"] == 5


# --------------------------------------------------------------------------- market


def test_market_drops_findings_with_altered_numbers(
    guards: TaskGuardrails, ctx: RunContext
) -> None:
    passed, value = run(
        guards.market,
        {
            "summary": "AI is growing.",
            "findings": [
                {
                    "claim": "Funding.",
                    "citation": cite("Aurora Vision raised US$ 12 million in a Series A"),
                },
                {
                    "claim": "More funding.",
                    "citation": cite("Aurora Vision raised US$ 95 million in a Series A"),
                },
            ],
        },
    )
    assert passed
    assert isinstance(value, MarketOutput)
    assert [f.claim for f in value.findings] == ["Funding."]
    assert ctx.stats.dropped_claims == {"market_analysis_task": 1}


@pytest.mark.parametrize(
    "findings",
    [[], [{"claim": "x", "citation": cite("a sentence that is nowhere to be found")}]],
)
def test_market_retries_without_verified_findings(
    guards: TaskGuardrails, findings: list[dict[str, Any]]
) -> None:
    passed, _ = run(guards.market, {"summary": "s", "findings": findings})
    assert not passed


# --------------------------------------------------------------------------- validation


def rating(dimension: Dimension, score: int, urls: list[str]) -> dict[str, Any]:
    return {"dimension": dimension.value, "score": score, "rationale": "r", "evidence_urls": urls}


def test_validation_completes_and_checks_the_ratings(
    guards: TaskGuardrails, ctx: RunContext
) -> None:
    accept_aurora(guards)
    passed, value = run(
        guards.validation,
        {
            "validations": [
                {
                    "startup_id": "aurora.example",
                    "scores": [
                        rating(Dimension.TECHNOLOGY_INNOVATION, 4, [AURORA, AURORA]),
                        rating(Dimension.TECHNOLOGY_INNOVATION, 1, []),  # duplicate: ignored
                        rating(Dimension.TRACTION, 4, ["https://never-retrieved.example"]),
                    ],
                    "summary": "Strong.",
                }
            ]
        },
    )
    assert passed
    assert isinstance(value, ValidationOutput)
    (checked,) = value.validations
    scores = {s.dimension: s for s in checked.scores}
    assert [s.dimension for s in checked.scores] == list(Dimension)  # rubric order
    assert scores[Dimension.TECHNOLOGY_INNOVATION].score == 4
    assert scores[Dimension.TECHNOLOGY_INNOVATION].evidence_urls == [AURORA]
    assert scores[Dimension.TRACTION].score == 1  # capped: its only source was never retrieved
    assert scores[Dimension.TRACTION].evidence_urls == []
    assert scores[Dimension.TEAM_STRENGTH].rationale == NO_EVIDENCE
    assert ctx.stats.dropped_claims["validation_and_scoring_task"] == 1


def test_validation_scores_skipped_startups_as_no_evidence(
    guards: TaskGuardrails, ctx: RunContext
) -> None:
    discover(guards)
    run(
        guards.qualification,
        {
            "qualifications": [
                qualification("aurora.example"),
                qualification("caju.example", evidence=[cite("payment links for small shops")]),
            ]
        },
    )
    passed, value = run(
        guards.validation,
        {"validations": [{"startup_id": "aurora.example", "scores": [], "summary": "s"}]},
    )
    assert passed
    skipped = next(v for v in value.validations if v.startup_id == "caju.example")
    assert {s.score for s in skipped.scores} == {1}
    assert skipped.red_flags


def test_validation_retries_when_no_id_matches(guards: TaskGuardrails) -> None:
    accept_aurora(guards)
    passed, feedback = run(
        guards.validation, {"validations": [{"startup_id": "x", "scores": [], "summary": "s"}]}
    )
    assert not passed
    assert "aurora.example" in feedback


def test_guardrails_are_idempotent_across_retries(guards: TaskGuardrails, ctx: RunContext) -> None:
    accept_aurora(guards)
    accept_aurora(guards)
    assert ctx.accepted == ["aurora.example"]
    assert [r.startup.id for r in ctx.rejected] == ["caju.example"]
