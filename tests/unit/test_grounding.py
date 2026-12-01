"""Grounding is the trust boundary, so it is tested claim type by claim type."""

from __future__ import annotations

import pytest

from horizon.context import GroundingStats
from horizon.domain.models import Candidate, Citation, FundingRound, Leader, MarketFinding
from horizon.guardrails.grounding import (
    ground_candidates,
    is_filled,
    keep_supported,
    keep_verified,
    normalize_text,
    quote_in_text,
    verify_citation,
)
from tests.conftest import make_store, page_source

TEXT = (
    "Aurora Vision builds computer vision software for farms. "
    "The company raised US$ 5 million in a seed round in 2023. "
    "Sua plataforma de inteligência artificial monitora lavouras no Brasil. "
    "Its CTO said: “we train our own models on GPUs.”"
)
URL = "https://news.example/aurora"
STORE = make_store(page_source(URL, TEXT))


def cite(quote: str, url: str = URL, *, verified: bool = False) -> Citation:
    return Citation(url=url, quote=quote, verified=verified)


# --------------------------------------------------------------------------- quote_in_text


@pytest.mark.parametrize(
    "quote",
    [
        "builds computer vision software for farms",
        "BUILDS   computer\nvision software FOR farms",  # case and whitespace
        '"we train our own models on GPUs."',  # straight vs curly quotes
        "plataforma de inteligencia artificial monitora lavouras",  # accents dropped
        "...raised US$ 5 million in a seed round...",  # wrapping ellipses
        "raised US$ 5 milion in a seed round",  # a typo
        "raised US$ 5 million in a seed round in 2023",
    ],
)
def test_quote_in_text_accepts_faithful_quotes(quote: str) -> None:
    assert quote_in_text(quote, TEXT)


@pytest.mark.parametrize(
    "quote",
    [
        "raised US$ 50 million in a seed round",  # inflated figure: fuzzy ~97, must fail
        "raised US$ 5 million in a seed round in 2024",  # changed year
        "raised US$ 5 million in a seed round in 202",  # truncated number
        "raised US$ 5 billion in a series B round",
        "builds robots for warehouses in Mexico",  # unrelated
        "farms",  # present, but too short to prove anything
        "",
    ],
)
def test_quote_in_text_rejects_unfaithful_or_unverifiable_quotes(quote: str) -> None:
    assert not quote_in_text(quote, TEXT)


def test_quote_in_text_threshold_controls_fuzziness() -> None:
    sloppy = "builds computr vison sofware for farms"
    assert quote_in_text(sloppy, TEXT, threshold=85)
    assert not quote_in_text(sloppy, TEXT, threshold=99)


def test_short_quote_rejected_even_when_exact() -> None:
    assert not quote_in_text("seed round", TEXT)  # 10 chars


def test_normalize_text_folds_typography() -> None:
    assert normalize_text("  Inteligência Artificial — “IA”  ") == (
        'inteligencia artificial - "ia"'
    )


# --------------------------------------------------------------------------- citations


def test_verify_citation_checks_the_cited_url_only() -> None:
    other = "https://other.example/page"
    store = make_store(page_source(URL, TEXT), page_source(other, "Nothing relevant here."))
    quote = "builds computer vision software for farms"

    assert verify_citation(cite(quote), store).verified
    assert not verify_citation(cite(quote, other), store).verified  # right quote, wrong page
    assert not verify_citation(cite(quote, "https://never-fetched.example"), store).verified


def test_verify_citation_ignores_the_models_verified_flag() -> None:
    claimed = cite("a quote that appears nowhere at all", verified=True)
    assert not verify_citation(claimed, STORE).verified


def test_verify_citation_matches_url_with_trailing_slash() -> None:
    assert verify_citation(cite("builds computer vision software", URL + "/"), STORE).verified


def test_keep_verified_returns_kept_in_order_and_dropped_count() -> None:
    good_1 = cite("builds computer vision software")
    good_2 = cite("monitora lavouras no Brasil")
    kept, dropped = keep_verified([good_1, cite("fabricated sentence here"), good_2], STORE)
    assert [c.quote for c in kept] == [good_1.quote, good_2.quote]
    assert all(c.verified for c in kept)
    assert dropped == 1


# --------------------------------------------------------------------------- candidates


def test_ground_candidates_keeps_verified_evidence_and_drops_empty_candidates() -> None:
    real = Candidate(
        name="Aurora Vision",
        evidence=[cite("builds computer vision software"), cite("raised US$ 50 million")],
    )
    junk = Candidate(name="FariasGiovanna SassoNatalie", evidence=[cite("not in the source")])
    bare = Candidate(name="No Evidence Inc")

    grounded = ground_candidates([real, junk, bare], STORE)

    assert [c.name for c in grounded] == ["Aurora Vision"]
    assert [c.quote for c in grounded[0].evidence] == ["builds computer vision software"]
    assert grounded[0].evidence[0].verified
    assert not real.evidence[0].verified  # input left untouched


# --------------------------------------------------------------------------- self-cited claims


def test_keep_supported_works_for_every_claim_type() -> None:
    rounds = [
        FundingRound(stage="Series B", amount_usd=5e7, citation=cite("raised US$ 50 million")),
        FundingRound(stage="seed", amount_usd=5e6, citation=cite("raised US$ 5 million")),
    ]
    leaders = [
        Leader(name="Ana", role="CTO", citation=cite("we train our own models on GPUs")),
        Leader(name="Bob", role="CEO", citation=cite("Bob is the visionary CEO")),
    ]
    findings = [MarketFinding(claim="Farms use AI.", citation=cite("monitora lavouras no Brasil"))]

    kept_rounds, dropped_rounds = keep_supported(rounds, STORE)
    kept_leaders, dropped_leaders = keep_supported(leaders, STORE)
    kept_findings, dropped_findings = keep_supported(findings, STORE)

    assert [r.stage for r in kept_rounds] == ["seed"]  # the inflated figure fails
    assert [leader.name for leader in kept_leaders] == ["Ana"]
    assert len(kept_findings) == 1
    assert (dropped_rounds, dropped_leaders, dropped_findings) == (1, 1, 0)
    assert all(c.citation.verified for c in [*kept_rounds, *kept_leaders, *kept_findings])
    assert not rounds[1].citation.verified  # input left untouched


@pytest.mark.parametrize(
    ("value", "filled"),
    [(None, False), ("", False), ([], False), ("Campinas", True), (2019, True), (["cv"], True)],
)
def test_is_filled(value: object, filled: bool) -> None:
    assert is_filled(value) is filled


def test_grounding_stats_counts_per_task() -> None:
    stats = GroundingStats()
    stats.add("discovery_task", 2)
    stats.add("discovery_task", 0)
    stats.add("market_analysis_task", 3)
    assert stats.dropped_claims == {"discovery_task": 2, "market_analysis_task": 3}
    assert stats.total == 5
