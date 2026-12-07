"""Eval metrics on hand-built runs with fictional companies (no network, no LLM)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from horizon.domain.models import (
    Assessment,
    Citation,
    Dimension,
    DimensionScore,
    FundingRound,
    Leader,
    MarketFinding,
    MarketReport,
    Profile,
    RejectedCandidate,
    RelevanceVerdict,
    RunManifest,
    RunResult,
    ScoredStartup,
    Source,
    StageMetrics,
    Startup,
    Tier,
)
from horizon.evals import (
    DatasetError,
    GoldenItem,
    evaluate,
    load_dataset,
    load_run_result,
    render_markdown,
    run_eval,
    write_report,
)
from horizon.evals.metrics import MARKET_SUBJECT, GoldenMatcher, gate_metrics

REPO_ROOT = Path(__file__).resolve().parents[2]


def substring_checker(quote: str, text: str) -> bool:
    """Deterministic stand-in for the guardrails' fuzzy matcher."""
    return " ".join(quote.split()).lower() in " ".join(text.split()).lower()


# --------------------------------------------------------------------------- builders

GOLDEN = [
    GoldenItem(
        name="Acme Vision",
        domain="acmevision.ai",
        country="Brazil",
        is_ai_startup=True,
        gpu_relevance="high",
        aliases=["AcmeVision Tecnologia"],
    ),
    GoldenItem(
        name="Pampa Robotics",
        domain="pamparobotics.com.br",
        country="Brazil",
        is_ai_startup=True,
        gpu_relevance="medium",
    ),
    GoldenItem(
        name="Tupi Speech",
        domain="tupispeech.io",
        country="Brazil",
        is_ai_startup=True,
        gpu_relevance="medium",
    ),
    GoldenItem(
        name="Ipê Health",
        domain="ipehealth.com.br",
        country="Brazil",
        is_ai_startup=True,
        gpu_relevance="low",
    ),
    GoldenItem(
        name="Jaguar Ledger", domain="jaguarledger.com", country="Brazil", is_ai_startup=False
    ),
    GoldenItem(
        name="Serra Capital", domain="serracapital.vc", country="Brazil", is_ai_startup=False
    ),
    GoldenItem(name="Nopal Data", domain="nopaldata.mx", country="Mexico", is_ai_startup=True),
]


def make_startup(name: str, domain: str | None = None, aliases: list[str] | None = None) -> Startup:
    return Startup(
        id=domain or name.lower().replace(" ", "-"),
        name=name,
        domain=domain,
        website=f"https://www.{domain}/" if domain else None,
        aliases=aliases or [],
    )


def make_scored(
    startup: Startup,
    *,
    tier: Tier = "tier_2",
    citations: list[Citation] | None = None,
    profile: Profile | None = None,
) -> ScoredStartup:
    return ScoredStartup(
        startup=startup.model_copy(update={"citations": citations or []}),
        verdict=RelevanceVerdict(
            is_ai_company=True, in_target_country=True, confidence=0.9, rationale="AI product"
        ),
        profile=profile or Profile(),
        assessment=Assessment(
            scores=[DimensionScore(dimension=d, score=3, rationale="ok") for d in Dimension],
            summary="fictional",
        ),
        weighted_score=60.0,
        confidence=0.8,
        tier=tier,
    )


def make_result(
    *,
    run_id: str = "run-1",
    model: str = "gpt-test",
    country: str = "Brazil",
    startups: list[ScoredStartup] | None = None,
    rejected: list[Startup] | None = None,
    sources: list[Source] | None = None,
    cost_usd: float = 0.30,
    seconds: float = 120.0,
) -> RunResult:
    started = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    return RunResult(
        manifest=RunManifest(
            run_id=run_id,
            started_at=started,
            finished_at=started + timedelta(seconds=seconds),
            country=country,
            model=model,
            stages=[StageMetrics(name="extract", seconds=seconds * 2, cost_usd=cost_usd)],
            status="success",
        ),
        startups=startups or [],
        rejected=[RejectedCandidate(startup=s, reason="not an AI company") for s in rejected or []],
        sources=sources or [],
    )


def standard_run(**kwargs: object) -> RunResult:
    """2 golden positives + 1 golden negative accepted; 1 positive + 1 negative rejected;
    1 unknown company scored. Golden positive 'Ipê Health' is never seen."""
    scored = [
        make_scored(make_startup("Acme Vision", "acmevision.ai"), tier="tier_1"),
        make_scored(make_startup("Pampa Robotics Ltda", None)),  # fuzzy-name match
        make_scored(make_startup("Jaguar Ledger", "app.jaguarledger.com"), tier="tier_3"),
        make_scored(make_startup("Cerrado Mind", "cerradomind.ai")),  # not in golden set
    ]
    rejected = [
        make_startup("Tupi Speech", "tupispeech.io"),
        make_startup("Serra Capital", "serracapital.vc"),
    ]
    return make_result(startups=scored, rejected=rejected, **kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- dataset


def test_load_dataset_normalizes_and_skips_comments(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    rows = [
        {
            "name": "Acme Vision",
            "domain": "https://www.AcmeVision.ai/about",
            "country": "Brazil",
            "is_ai_startup": True,
            "gpu_relevance": "high",
            "notes": "",
            "verified": False,
        },
        {
            "name": "Jaguar Ledger",
            "domain": "jaguarledger.com",
            "country": "Brazil",
            "is_ai_startup": False,
        },
    ]
    path.write_text(
        "// fictional test data\n\n" + "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    items = load_dataset(path)
    assert [i.domain for i in items] == ["acmevision.ai", "jaguarledger.com"]
    assert items[1].gpu_relevance == "none"
    assert items[1].verified is False


def test_load_dataset_rejects_duplicates_and_bad_rows(tmp_path: Path) -> None:
    row = {"name": "A", "domain": "a.com", "country": "Brazil", "is_ai_startup": True}
    dup = tmp_path / "dup.jsonl"
    dup.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="duplicate"):
        load_dataset(dup)

    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({**row, "gpu_relevance": "extreme"}) + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match=r"bad\.jsonl:1"):
        load_dataset(bad)


def test_shipped_golden_set_loads() -> None:
    items = load_dataset(REPO_ROOT / "evals" / "datasets" / "golden.jsonl")
    countries = {i.country for i in items}
    assert {"Brazil", "Mexico"} <= countries
    assert any(i.is_ai_startup for i in items)
    assert any(not i.is_ai_startup for i in items)


# --------------------------------------------------------------------------- matching


def test_matcher_uses_domain_then_fuzzy_name() -> None:
    m = GoldenMatcher(GOLDEN)
    by_domain = make_startup("Totally Different Name", "acmevision.ai")
    assert (hit := m.match(by_domain)) is not None and hit.name == "Acme Vision"
    by_subdomain = make_startup("x", "app.jaguarledger.com")
    assert (hit := m.match(by_subdomain)) is not None and hit.name == "Jaguar Ledger"
    by_alias = make_startup("AcmeVision Tecnologia Ltda")
    assert (hit := m.match(by_alias)) is not None and hit.name == "Acme Vision"
    by_accent = make_startup("Ipe Health")
    assert (hit := m.match(by_accent)) is not None and hit.name == "Ipê Health"
    assert m.match(make_startup("Acme Robotics", "acmerobotics.com")) is None


def test_matcher_does_not_fuzz_short_names() -> None:
    m = GoldenMatcher(
        [GoldenItem(name="Nu", domain="nu.com", country="Brazil", is_ai_startup=False)]
    )
    assert m.match(make_startup("Nuo")) is None
    assert m.match(make_startup("NU")) is not None


# --------------------------------------------------------------------------- metrics


def test_discovery_recall_counts_scored_and_rejected() -> None:
    report = evaluate([standard_run()], GOLDEN, quote_checker=substring_checker)
    run = report.runs[0]
    # Brazil positives: Acme, Pampa, Tupi, Ipê. Seen: Acme, Pampa (scored), Tupi (rejected).
    assert run.golden_positives == 4
    assert run.golden_negatives == 2
    assert (run.discovery_recall.numerator, run.discovery_recall.denominator) == (3, 4)
    assert run.discovery_recall.value == pytest.approx(0.75)
    assert run.missed_positives == ["Ipê Health"]  # Mexico's Nopal Data is out of scope


def test_relevance_gate_confusion_matrix() -> None:
    run = evaluate([standard_run()], GOLDEN, quote_checker=substring_checker).runs[0]
    g = run.gate
    assert (g.tp, g.fp, g.fn, g.tn) == (2, 1, 1, 1)
    assert g.precision == pytest.approx(2 / 3)
    assert g.recall == pytest.approx(2 / 3)
    assert g.f1 == pytest.approx(2 / 3)
    assert run.gate_false_positives == ["Jaguar Ledger"]
    assert run.gate_false_negatives == ["Tupi Speech"]


def test_gate_metrics_edge_cases() -> None:
    empty = gate_metrics(0, 0, 0, 0)
    assert empty.precision is None and empty.recall is None and empty.f1 is None
    all_wrong = gate_metrics(0, 2, 3, 0)
    assert all_wrong.precision == 0.0 and all_wrong.recall == 0.0 and all_wrong.f1 == 0.0


def test_unknown_entity_rate_cost_latency_and_tiers() -> None:
    run = evaluate([standard_run()], GOLDEN, quote_checker=substring_checker).runs[0]
    assert run.unknown_entities == ["Cerrado Mind"]
    assert run.unknown_entity_rate.value == pytest.approx(1 / 4)
    assert run.total_cost_usd == pytest.approx(0.30)
    assert run.cost_per_scored_startup == pytest.approx(0.30 / 4)
    assert run.latency_s == pytest.approx(120.0)  # wall clock, not the 240s stage sum
    assert run.tier_distribution == {"tier_1": 1, "tier_2": 2, "tier_3": 1}


def test_citation_audit_catches_tampered_quote_and_missing_source() -> None:
    page = "Acme Vision trains computer-vision models on NVIDIA GPUs for crop inspection."
    good = Citation(
        url="https://acmevision.ai/about", quote="trains computer-vision models", verified=True
    )
    tampered = Citation(
        url="https://acmevision.ai/about/",  # trailing slash must still resolve the source
        quote="trains foundation models on 10,000 GPUs",
        verified=True,
    )
    orphan = Citation(url="https://news.example/acme", quote="raised a Series B", verified=True)
    funding = FundingRound(stage="Seed", citation=good)  # duplicate (url, quote): counted once
    leader = Leader(
        name="Ana Souza",
        role="CTO",
        citation=Citation(url="https://acmevision.ai/team", quote="Ana Souza, CTO"),
    )
    profile = Profile(citations=[tampered], funding_rounds=[funding], leaders=[leader])
    result = make_result(
        startups=[
            make_scored(
                make_startup("Acme Vision", "acmevision.ai"),
                citations=[good, orphan],
                profile=profile,
            ),
        ],
        sources=[
            Source(url="https://acmevision.ai/about", text=page),
            Source(
                url="https://acmevision.ai/team", text="Our team: Ana Souza, CTO and co-founder"
            ),
        ],
    )
    audit = evaluate([result], GOLDEN, quote_checker=substring_checker).runs[0].citations
    assert audit.checked == 4
    assert audit.valid == 2
    assert audit.source_missing == 1
    assert audit.claimed_verified_but_failed == 2
    assert audit.validity == pytest.approx(0.5)
    reasons = {(f.quote, f.reason) for f in audit.failures}
    assert reasons == {
        ("trains foundation models on 10,000 GPUs", "quote_not_found"),
        ("raised a Series B", "source_missing"),
    }


def test_citation_audit_includes_market_findings() -> None:
    news = "Brazilian AI startups raised US$ 1.2 billion in 2025, up from 2024."
    shared = Citation(url="https://acmevision.ai/about", quote="trains vision models")
    market = MarketReport(
        summary="Growing market.",
        findings=[
            MarketFinding(
                claim="Funding grew.",
                citation=Citation(
                    url="https://news.example/ai", quote="raised US$ 1.2 billion", verified=True
                ),
            ),
            MarketFinding(
                claim="Invented.",
                citation=Citation(
                    url="https://news.example/ai", quote="raised US$ 9 billion", verified=True
                ),
            ),
            MarketFinding(claim="Duplicate of a startup citation.", citation=shared),
            MarketFinding(
                claim="No source.",
                citation=Citation(url="https://gone.example/x", quote="anything"),
            ),
        ],
    )
    result = make_result(
        startups=[make_scored(make_startup("Acme Vision", "acmevision.ai"), citations=[shared])],
        sources=[
            Source(url="https://news.example/ai", text=news),
            Source(url="https://acmevision.ai/about", text="Acme trains vision models."),
        ],
    )
    result.market = market

    audit = evaluate([result], GOLDEN, quote_checker=substring_checker).runs[0].citations

    assert (audit.checked, audit.valid, audit.source_missing) == (4, 2, 1)
    assert audit.claimed_verified_but_failed == 1
    failures = {(f.startup, f.quote, f.reason) for f in audit.failures}
    assert failures == {
        (MARKET_SUBJECT, "raised US$ 9 billion", "quote_not_found"),
        (MARKET_SUBJECT, "anything", "source_missing"),
    }
    assert "| Market context | quote_not_found |" in render_markdown(
        evaluate([result], GOLDEN, quote_checker=substring_checker)
    )


def test_citation_audit_without_market_is_unchanged() -> None:
    result = make_result(startups=[make_scored(make_startup("Acme Vision", "acmevision.ai"))])
    assert result.market is None
    audit = evaluate([result], GOLDEN, quote_checker=substring_checker).runs[0].citations
    assert (audit.checked, audit.validity) == (0, None)


def test_citation_audit_with_grounding_quote_checker() -> None:
    """Uses the real grounding matcher when the guardrails module is available."""
    ground = pytest.importorskip("horizon.guardrails.grounding")
    page = (
        "Acme Vision trains computer-vision models on NVIDIA GPUs for crop inspection. "
        "In 2024 the company raised US$ 15 million in a Series A."
    )
    url = "https://acmevision.ai"
    real = Citation(url=url, quote="trains computer-vision models on NVIDIA GPUs")
    invented = Citation(url=url, quote="Acme Vision was acquired by a bank in 2019")
    one_digit = Citation(url=url, quote="the company raised US$ 16 million in a Series A")
    result = make_result(
        startups=[
            make_scored(
                make_startup("Acme Vision", "acmevision.ai"),
                citations=[real, invented, one_digit],
            )
        ],
        sources=[Source(url=url, text=page)],
    )
    assert ground.quote_in_text(real.quote, page)
    audit = evaluate([result], GOLDEN).runs[0].citations  # default checker
    assert (audit.checked, audit.valid) == (3, 1)
    assert {f.quote for f in audit.failures} == {invented.quote, one_digit.quote}


def test_groups_runs_by_model_and_pools_micro_averages() -> None:
    a1 = standard_run(run_id="a1", model="model-a", cost_usd=0.40, seconds=100)
    a2 = make_result(
        run_id="a2",
        model="model-a",
        startups=[make_scored(make_startup("Ipê Health", "ipehealth.com.br"))],
        cost_usd=0.10,
        seconds=50,
    )
    b1 = make_result(
        run_id="b1",
        model="model-b",
        startups=[make_scored(make_startup("Acme Vision", "acmevision.ai"))],
        rejected=[make_startup("Jaguar Ledger", "jaguarledger.com")],
        cost_usd=0.05,
        seconds=30,
    )
    report = evaluate([a1, b1, a2], GOLDEN, quote_checker=substring_checker)
    assert [g.model for g in report.by_model] == ["model-a", "model-b"]
    a, b = report.by_model
    assert a.runs == 2 and a.run_ids == ["a1", "a2"]
    assert (a.discovery_recall.numerator, a.discovery_recall.denominator) == (4, 8)
    assert a.scored == 5
    assert a.total_cost_usd == pytest.approx(0.50)
    assert a.cost_per_scored_startup == pytest.approx(0.10)
    assert a.mean_latency_s == pytest.approx(75.0)
    assert (a.gate.tp, a.gate.fp, a.gate.fn, a.gate.tn) == (3, 1, 1, 1)
    assert (b.gate.tp, b.gate.tn) == (1, 1) and b.gate.precision == 1.0
    assert report.aggregate.runs == 3
    assert report.aggregate.discovery_recall.denominator == 12
    assert report.dataset_size == len(GOLDEN) and report.dataset_verified == 0


def test_country_aliases_and_empty_runs() -> None:
    report = evaluate(
        [make_result(country="Brasil"), make_result(run_id="mx", country="México")],
        GOLDEN,
        quote_checker=substring_checker,
    )
    br, mx = report.runs
    assert br.golden_positives == 4
    assert mx.golden_positives == 1
    assert br.cost_per_scored_startup is None
    assert br.unknown_entity_rate.value is None
    assert br.citations.validity is None


# --------------------------------------------------------------------------- rendering & IO


def test_render_markdown_compares_models_side_by_side() -> None:
    report = evaluate(
        [standard_run(model="model-a"), standard_run(run_id="run-2", model="model-b")],
        GOLDEN,
        quote_checker=substring_checker,
    )
    md = render_markdown(report)
    assert "## Comparison by model" in md
    assert "| `model-a` | 1 | 4 | 75.0% (3/4) | 66.7% | 66.7% | 66.7% |" in md
    assert "`model-b`" in md and "**all**" in md
    assert "Draft labels" in md  # no golden item is verified
    assert "## Metric definitions" in md and "## Caveats" in md
    assert "Ipê Health" in md  # missed positive listed in the details


def test_write_report_and_load_run_result(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "run-1"
    run_dir.mkdir(parents=True)
    (run_dir / "result.json").write_text(standard_run().model_dump_json(), encoding="utf-8")
    dataset = tmp_path / "golden.jsonl"
    dataset.write_text(
        "\n".join(item.model_dump_json() for item in GOLDEN) + "\n", encoding="utf-8"
    )

    assert load_run_result(run_dir).manifest.run_id == "run-1"
    report = run_eval(dataset, [run_dir / "result.json"], quote_checker=substring_checker)
    md_path, json_path = write_report(report, tmp_path / "results", stem="cmp")
    assert md_path.read_text(encoding="utf-8").startswith("# Horizon evaluation report")
    assert json.loads(json_path.read_text(encoding="utf-8"))["runs"][0]["run_id"] == "run-1"
