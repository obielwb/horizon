from __future__ import annotations

import random

import pytest

from horizon.config import DEFAULT_WEIGHTS, ScoringConfig
from horizon.domain.models import (
    Assessment,
    Citation,
    Dimension,
    DimensionScore,
    FundingRound,
    Leader,
    Profile,
    RelevanceVerdict,
)
from horizon.scoring import (
    confidence,
    dimension_points,
    final_score,
    score_startup,
    tier_for,
    weighted_score,
)
from tests.conftest import startup

SCORING = ScoringConfig()


def assessment(scores: dict[Dimension, int], *, evidenced: bool = False) -> Assessment:
    urls = ["https://a.example/x"] if evidenced else []
    return Assessment(
        scores=[
            DimensionScore(dimension=d, score=s, rationale="r", evidence_urls=urls)
            for d, s in scores.items()
        ],
        summary="s",
    )


def uniform(score: int, *, evidenced: bool = False) -> Assessment:
    return assessment(dict.fromkeys(Dimension, score), evidenced=evidenced)


def cite(url: str, quote: str = "a verified quote", *, verified: bool = True) -> Citation:
    return Citation(url=url, quote=quote, verified=verified)


VERDICT = RelevanceVerdict(is_ai_company=True, confidence=0.9, rationale="AI.")


# --------------------------------------------------------------------------- weighted score


@pytest.mark.parametrize(
    ("score", "points"), [(1, 0.0), (2, 25.0), (3, 50.0), (4, 75.0), (5, 100.0)]
)
def test_dimension_points_maps_1_to_5_onto_0_to_100(score: int, points: float) -> None:
    assert dimension_points(score) == points


@pytest.mark.parametrize(("score", "expected"), [(1, 0.0), (3, 50.0), (5, 100.0)])
def test_weighted_score_of_uniform_ratings(score: int, expected: float) -> None:
    assert weighted_score(uniform(score), DEFAULT_WEIGHTS) == pytest.approx(expected)


def test_weighted_score_uses_the_weights() -> None:
    only_tech = assessment({d: 5 if d is Dimension.TECHNOLOGY_INNOVATION else 1 for d in Dimension})
    assert weighted_score(only_tech, DEFAULT_WEIGHTS) == pytest.approx(25.0)  # weight 0.25


def test_missing_dimension_counts_as_no_evidence() -> None:
    partial = assessment({Dimension.TECHNOLOGY_INNOVATION: 5})
    assert weighted_score(partial, DEFAULT_WEIGHTS) == pytest.approx(25.0)


def random_assessments(n: int, seed: int = 7) -> list[Assessment]:
    rng = random.Random(seed)
    return [assessment({d: rng.randint(1, 5) for d in Dimension}) for _ in range(n)]


@pytest.mark.parametrize("dimension", list(Dimension))
def test_weighted_score_is_monotonic_in_every_dimension(dimension: Dimension) -> None:
    for base in random_assessments(200):
        rated = base.score_for(dimension)
        assert rated is not None
        if rated.score == 5:
            continue
        raised = assessment(
            {s.dimension: s.score + (s.dimension is dimension) for s in base.scores}
        )
        assert weighted_score(raised, DEFAULT_WEIGHTS) > weighted_score(base, DEFAULT_WEIGHTS)


def test_scores_are_bounded_for_random_inputs() -> None:
    rng = random.Random(11)
    for item in random_assessments(300):
        weighted = weighted_score(item, DEFAULT_WEIGHTS)
        conf = rng.random()
        assert 0.0 <= weighted <= 100.0
        assert 0.0 <= final_score(weighted, conf) <= weighted


# --------------------------------------------------------------------------- confidence


def test_confidence_is_zero_without_any_evidence() -> None:
    assert confidence(startup(), Profile(), uniform(1)) == 0.0


def test_confidence_is_one_with_full_coverage() -> None:
    urls = ["https://a.example/1", "https://b.example/2", "https://c.example/3"]
    profile = Profile(
        product_summary="x",
        ai_capabilities=["cv"],
        gpu_workload_signals=["gpu"],
        founded_year=2020,
        headquarters="SP",
        employee_range="11-50",
        funding_rounds=[FundingRound(citation=cite(urls[0], "funding quote"))],
        leaders=[Leader(name="A", role="CTO", citation=cite(urls[1], "leader quote"))],
        citations=[cite(u, f"quote {i}") for i, u in enumerate(urls)],
    )
    item = startup(citations=[cite(urls[2], "discovery quote")])
    assert confidence(item, profile, uniform(3, evidenced=True)) == pytest.approx(1.0)


def test_confidence_components() -> None:
    # 3 verified citations (one unverified ignored, one duplicate ignored), 1 domain,
    # 2 of 8 profile facts, 0 of 6 dimensions evidenced.
    same = cite("https://a.example/1", "q1")
    profile = Profile(
        product_summary="x",
        founded_year=2020,
        citations=[same, cite("https://a.example/2", "q2"), cite("https://a.example/3", "q3")],
    )
    item = startup(citations=[same, cite("https://z.example", "nope", verified=False)])
    expected = (3 / 6 + 1 / 3 + 2 / 8 + 0 / 6) / 4
    assert confidence(item, profile, uniform(2)) == pytest.approx(expected)


def test_confidence_rewards_independent_domains() -> None:
    one_domain = Profile(citations=[cite(f"https://a.example/{i}", f"q{i}") for i in range(3)])
    three_domains = Profile(citations=[cite(f"https://{d}.example/", "q") for d in "abc"])
    assert confidence(startup(), three_domains, uniform(1)) > confidence(
        startup(), one_domain, uniform(1)
    )


def test_confidence_bounded_for_heavy_evidence() -> None:
    profile = Profile(citations=[cite(f"https://s{i}.example", f"quote {i}") for i in range(50)])
    assert 0.0 <= confidence(startup(), profile, uniform(5, evidenced=True)) <= 1.0


# --------------------------------------------------------------------------- final score, tiers


@pytest.mark.parametrize(
    ("weighted", "conf", "expected"),
    [(80.0, 1.0, 80.0), (80.0, 0.0, 40.0), (80.0, 0.5, 60.0), (0.0, 1.0, 0.0)],
)
def test_final_score_discounts_thin_evidence(weighted: float, conf: float, expected: float) -> None:
    assert final_score(weighted, conf) == pytest.approx(expected)


def test_final_score_is_monotonic_in_confidence() -> None:
    values = [final_score(70.0, c / 10) for c in range(11)]
    assert values == sorted(values)


@pytest.mark.parametrize(
    ("score", "tier"),
    [
        (100.0, "tier_1"),
        (70.0, "tier_1"),
        (69.99, "tier_2"),
        (50.0, "tier_2"),
        (49.99, "tier_3"),
        (0.0, "tier_3"),
    ],
)
def test_tier_boundaries(score: float, tier: str) -> None:
    assert tier_for(score, SCORING) == tier


def test_score_startup_reports_final_score_with_a_consistent_tier() -> None:
    item = startup(citations=[cite("https://a.example", "q")])
    scored = score_startup(item, VERDICT, Profile(), uniform(5, evidenced=True), SCORING)
    conf = confidence(item, Profile(), uniform(5, evidenced=True))
    assert scored.confidence == pytest.approx(conf, abs=1e-4)
    assert scored.weighted_score == pytest.approx(final_score(100.0, conf), abs=0.01)
    assert scored.tier == tier_for(scored.weighted_score, SCORING)


def test_score_startup_tiers_follow_config() -> None:
    lenient = ScoringConfig(tier_1_min=10.0, tier_2_min=5.0)
    scored = score_startup(startup(), VERDICT, Profile(), uniform(3), lenient)
    assert scored.weighted_score == pytest.approx(25.0)  # 50 * (0.5 + 0.5 * 0)
    assert scored.tier == "tier_1"
