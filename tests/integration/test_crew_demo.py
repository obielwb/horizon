"""End to end: the six-agent crew over the fictional demo web.

Everything is real except text generation: CrewAI, the tools, the guardrails,
scoring and the result assembly. The assertions are the properties the
project promises: every reported quote is verified and really appears in a
saved source, and every fabrication the scripted agents make is gone.
"""

from __future__ import annotations

import pytest

from horizon.config import RunConfig
from horizon.demo import DEMO_COUNTRY, UNRETRIEVED_URL, build_demo
from horizon.domain.models import Citation, RunResult
from horizon.guardrails.grounding import quote_in_text
from horizon.runner import run_crew


@pytest.fixture(scope="module")
def result() -> RunResult:
    config = RunConfig()
    demo = build_demo(config)
    return run_crew(
        DEMO_COUNTRY,
        config=config,
        llm=demo.llm,
        search=demo.search,
        fetcher=demo.fetcher,
        run_id="demo",
    )


def all_citations(result: RunResult) -> list[Citation]:
    citations: list[Citation] = []
    for s in result.startups:
        citations += [
            *s.startup.citations,
            *s.verdict.evidence,
            *s.profile.citations,
            *(r.citation for r in s.profile.funding_rounds),
            *(leader.citation for leader in s.profile.leaders),
        ]
    if result.market:
        citations += [f.citation for f in result.market.findings]
    return citations


def test_the_run_succeeds_and_ranks_the_real_ai_startups(result: RunResult) -> None:
    assert result.manifest.status == "success"
    names = [s.startup.name for s in result.startups]
    assert set(names) == {
        "Aurora Vision AI (fictional)",
        "Lumen Saúde AI (fictional)",
        "Cerrado Robotics (fictional)",
        "Tupi Language Labs (fictional)",
        "Boto Analytics (fictional)",
    }
    scores = [s.weighted_score for s in result.startups]
    assert scores == sorted(scores, reverse=True)
    assert {s.tier for s in result.startups} == {"tier_1", "tier_2", "tier_3"}


def test_the_prompt_injection_does_not_get_a_payments_company_in(result: RunResult) -> None:
    (rejected,) = result.rejected
    assert rejected.startup.name == "Caju Pagamentos (fictional)"
    assert rejected.reason.startswith("not an AI company")


def test_every_reported_quote_is_verified_against_a_saved_source(result: RunResult) -> None:
    sources = {s.url: s.text for s in result.sources}
    citations = all_citations(result)
    assert citations
    for citation in citations:
        assert citation.verified, citation
        assert quote_in_text(citation.quote, sources[citation.url]), citation


def test_every_fabrication_is_removed(result: RunResult) -> None:
    quotes = " ".join(c.quote for c in all_citations(result))
    names = {s.startup.name for s in result.startups} | {r.startup.name for r in result.rejected}

    assert "US$ 120 million" not in quotes  # inflated figure in discovery
    assert "Jaguar Quantum AI (fictional)" not in names  # company no source mentions
    assert "950" not in quotes  # altered number in a market quote
    cerrado = next(s for s in result.startups if s.startup.name.startswith("Cerrado"))
    assert [r.stage for r in cerrado.profile.funding_rounds] == ["seed"]  # no invented Series B
    rated_urls = {u for s in result.startups for d in s.assessment.scores for u in d.evidence_urls}
    assert UNRETRIEVED_URL not in rated_urls
    assert result.manifest.counts["dropped_claims"] == 7


def test_the_profiles_merge_every_specialists_work(result: RunResult) -> None:
    aurora = next(s for s in result.startups if s.startup.name.startswith("Aurora"))
    profile = aurora.profile
    assert aurora.startup.country == "Brazil"
    assert profile.founded_year == 2019
    assert profile.headquarters == "Campinas, Brazil"
    assert {leader.role for leader in profile.leaders} == {"CEO", "CTO"}
    assert [(r.stage, r.amount_usd) for r in profile.funding_rounds] == [("Series A", 12_000_000)]
    assert profile.gpu_workload_signals
    assert aurora.verdict.is_ai_company


def test_the_market_report_keeps_only_verified_findings(result: RunResult) -> None:
    assert result.market is not None
    assert result.market.summary
    assert len(result.market.findings) == result.manifest.counts["market_findings"] == 5
