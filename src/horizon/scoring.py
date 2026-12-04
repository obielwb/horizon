"""Scoring: pure functions, no LLM and no I/O.

v1 asked the validation agent for an overall score and a tier, which drifted
between runs, could not be explained, and ignored ``Config.SCORING_WEIGHTS``.
Here the agent only rates each rubric dimension (1-5), and the runner turns
those ratings into the reported score with a documented formula, weighted by
the run config and discounted by how much verified evidence backs them.
"""

from __future__ import annotations

from collections.abc import Mapping

from horizon.config import ScoringConfig
from horizon.domain.models import (
    Assessment,
    Citation,
    Dimension,
    Profile,
    RelevanceVerdict,
    ScoredStartup,
    Startup,
    Tier,
)
from horizon.guardrails._urls import registered_domain
from horizon.guardrails.grounding import PROFILE_FACT_FIELDS, is_filled

CITATIONS_FOR_FULL_CONFIDENCE = 6
DOMAINS_FOR_FULL_CONFIDENCE = 3
EVIDENCE_FLOOR = 0.5
"""Share of the weighted score kept at zero confidence; see :func:`final_score`."""


def dimension_points(score: int) -> float:
    """Map a 1-5 rubric score to 0-100 linearly: 1 -> 0, 3 -> 50, 5 -> 100."""
    return (score - 1) / 4 * 100


def weighted_score(assessment: Assessment, weights: Mapping[Dimension, float]) -> float:
    """Weighted mean of :func:`dimension_points`, in [0, 100].

    A dimension missing from the assessment counts as 0 points (a score of 1,
    "no evidence"). Weights are validated to sum to 1 by ``ScoringConfig``.
    """
    total = 0.0
    for dimension, weight in weights.items():
        rated = assessment.score_for(dimension)
        total += weight * dimension_points(rated.score if rated else 1)
    return min(max(total, 0.0), 100.0)


def _verified_citations(startup: Startup, profile: Profile) -> list[Citation]:
    citations = [
        *startup.citations,
        *profile.citations,
        *(r.citation for r in profile.funding_rounds),
        *(leader.citation for leader in profile.leaders),
    ]
    unique = {(c.url, c.quote): c for c in citations if c.verified}
    return list(unique.values())


def confidence(startup: Startup, profile: Profile, assessment: Assessment) -> float:
    """How well the evidence covers the claims, in [0, 1].

    The mean of four coverage ratios, each capped at 1:

    * citations: verified citations / 6 (unique by url + quote, across the
      startup's discovery evidence and the profile, including the quotes on
      funding rounds and leaders),
    * corroboration: distinct registered domains among those citations / 3,
      so ten quotes from one press release count less than three outlets,
    * profile: filled profile facts / all profile facts,
    * judgment: dimensions whose rating lists evidence URLs / 6 dimensions.

    ``confidence = (citations + corroboration + profile + judgment) / 4``
    """
    citations = _verified_citations(startup, profile)
    domains = {d for c in citations if (d := registered_domain(c.url)) is not None}
    filled = sum(is_filled(getattr(profile, name)) for name in PROFILE_FACT_FIELDS)
    evidenced = sum(1 for d in Dimension if (s := assessment.score_for(d)) and s.evidence_urls)
    ratios = (
        min(len(citations) / CITATIONS_FOR_FULL_CONFIDENCE, 1.0),
        min(len(domains) / DOMAINS_FOR_FULL_CONFIDENCE, 1.0),
        filled / len(PROFILE_FACT_FIELDS),
        evidenced / len(Dimension),
    )
    return sum(ratios) / len(ratios)


def final_score(weighted: float, confidence_: float) -> float:
    """``weighted * (0.5 + 0.5 * confidence)``.

    Thin evidence pulls the score down: a startup rated highly on two
    quotes from one page keeps only about half of its weighted score, while a
    well-documented one keeps all of it. Ratings still dominate, so a
    well-documented weak startup cannot outrank a strong one by volume alone.
    """
    return weighted * (EVIDENCE_FLOOR + (1 - EVIDENCE_FLOOR) * confidence_)


def tier_for(score: float, config: ScoringConfig) -> Tier:
    if score >= config.tier_1_min:
        return "tier_1"
    if score >= config.tier_2_min:
        return "tier_2"
    return "tier_3"


def score_startup(
    startup: Startup,
    verdict: RelevanceVerdict,
    profile: Profile,
    assessment: Assessment,
    config: ScoringConfig,
) -> ScoredStartup:
    """Combine ratings and evidence coverage into the reported score and tier.

    ``ScoredStartup.weighted_score`` holds the confidence-adjusted
    :func:`final_score`, rounded to 2 decimals before tiering so that the
    reported number and its tier always agree.
    """
    coverage = confidence(startup, profile, assessment)
    score = round(final_score(weighted_score(assessment, config.weights), coverage), 2)
    return ScoredStartup(
        startup=startup,
        verdict=verdict,
        profile=profile,
        assessment=assessment,
        weighted_score=score,
        confidence=round(coverage, 4),
        tier=tier_for(score, config),
    )
