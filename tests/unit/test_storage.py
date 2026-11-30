from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from horizon.domain.models import (
    Assessment,
    Citation,
    Dimension,
    DimensionScore,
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
from horizon.storage.db import SCHEMA_VERSION, Database

T0 = datetime(2026, 11, 2, 9, 0, tzinfo=UTC)


def scored(
    startup_id: str, name: str, score: float, *, country: str = "Brazil", tier: Tier = "tier_2"
) -> ScoredStartup:
    url = f"https://{startup_id}/sobre"
    return ScoredStartup(
        startup=Startup(id=startup_id, name=name, domain=startup_id, website=url, country=country),
        verdict=RelevanceVerdict(
            is_ai_company=True,
            in_target_country=True,
            confidence=0.9,
            rationale=f"{name} trains its own models.",
            evidence=[Citation(url=url, quote=f"{name} treina modelos próprios", verified=True)],
        ),
        profile=Profile(product_summary=f"{name} builds AI products.", founded_year=2021),
        assessment=Assessment(
            scores=[DimensionScore(dimension=d, score=3, rationale="ok") for d in Dimension],
            summary=f"{name} is a promising fictional company.",
        ),
        weighted_score=score,
        confidence=0.8,
        tier=tier,
    )


def run(
    run_id: str,
    started_at: datetime,
    startups: list[ScoredStartup],
    *,
    country: str = "Brazil",
) -> RunResult:
    return RunResult(
        manifest=RunManifest(
            run_id=run_id,
            started_at=started_at,
            finished_at=started_at + timedelta(minutes=12),
            country=country,
            model="fake/scripted",
            stages=[StageMetrics(name="score", llm_calls=3, cost_usd=0.04)],
            counts={"scored": len(startups)},
            status="success",
        ),
        startups=startups,
        rejected=[
            RejectedCandidate(
                startup=Startup(id="padaria-do-ze.example", name="Padaria do Zé"),
                reason="not an AI company",
            )
        ],
        sources=[Source(url="https://news.example.com/ia", text="Notícia sobre IA.")],
    )


@pytest.fixture
def db(tmp_path: Path) -> Iterator[Database]:
    with Database(tmp_path / "nested" / "horizon.db") as database:
        yield database


def test_creates_parent_dirs_and_schema(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "horizon.db"
    with Database(path) as database:
        assert database.schema_version == SCHEMA_VERSION
    assert path.exists()


def test_reopening_keeps_data(tmp_path: Path) -> None:
    path = tmp_path / "horizon.db"
    with Database(path) as database:
        database.save_run(run("r1", T0, [scored("agrovisao.example", "AgroVisão", 72.5)]))
    with Database(path) as reopened:
        assert reopened.schema_version == SCHEMA_VERSION
        assert [m.run_id for m in reopened.list_runs()] == ["r1"]


def test_refuses_newer_schema(tmp_path: Path) -> None:
    path = tmp_path / "horizon.db"
    with sqlite3.connect(path) as conn:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    with pytest.raises(RuntimeError, match="newer than supported"):
        Database(path)


def test_save_and_load_round_trip(db: Database) -> None:
    result = run(
        "r1",
        T0,
        [
            scored("agrovisao.example", "AgroVisão", 72.5, tier="tier_1"),
            scored("credito-neural.example", "Crédito Neural", 55.0),
        ],
    )
    db.save_run(result)
    assert db.load_run("r1") == result
    assert db.load_run("missing") is None


def test_market_report_round_trips(db: Database) -> None:
    result = run("r1", T0, [scored("agrovisao.example", "AgroVisão", 72.5)])
    result.market = MarketReport(
        summary="O ecossistema de IA no Brasil cresce rápido.",
        findings=[
            MarketFinding(
                claim="AI funding grew in 2025.",
                citation=Citation(
                    url="https://news.example.com/ia", quote="Notícia sobre IA.", verified=True
                ),
            )
        ],
    )
    db.save_run(result)

    loaded = db.load_run("r1")

    assert loaded == result
    assert loaded is not None and loaded.market is not None
    assert loaded.market.findings[0].citation.verified is True


def test_runs_without_market_load_with_none(tmp_path: Path) -> None:
    """Rows written before the market agent existed have no "market" key in their JSON."""
    path = tmp_path / "horizon.db"
    result = run("old", T0, [])
    with Database(path) as database:
        database.save_run(result)
    legacy = result.model_dump_json(exclude={"market"})
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("UPDATE runs SET result_json = ? WHERE run_id = 'old'", (legacy,))
    with Database(path) as database:
        loaded = database.load_run("old")
    assert loaded is not None and loaded.market is None


def test_list_runs_newest_first_with_limit(db: Database) -> None:
    for i, run_id in enumerate(["r1", "r2", "r3"]):
        db.save_run(run(run_id, T0 + timedelta(days=i), []))
    assert [m.run_id for m in db.list_runs()] == ["r3", "r2", "r1"]
    assert [m.run_id for m in db.list_runs(limit=2)] == ["r3", "r2"]
    assert db.list_runs()[0].total_cost_usd == pytest.approx(0.04)


def test_latest_startups_uses_most_recent_assessment(db: Database) -> None:
    db.save_run(
        run(
            "r1",
            T0,
            [
                scored("agrovisao.example", "AgroVisão", 60.0),
                scored("credito-neural.example", "Crédito Neural", 80.0),
            ],
        )
    )
    db.save_run(run("r2", T0 + timedelta(days=7), [scored("agrovisao.example", "AgroVisão", 90.0)]))

    latest = db.latest_startups()

    assert [(s.startup.id, s.weighted_score) for s in latest] == [
        ("agrovisao.example", 90.0),
        ("credito-neural.example", 80.0),
    ]


def test_latest_startups_filters_by_run_country(db: Database) -> None:
    db.save_run(run("br", T0, [scored("agrovisao.example", "AgroVisão", 70.0)]))
    db.save_run(
        run(
            "mx",
            T0,
            [scored("maiz-ia.example", "Maíz IA", 65.0, country="Mexico")],
            country="Mexico",
        )
    )
    assert [s.startup.name for s in db.latest_startups("mexico")] == ["Maíz IA"]
    assert len(db.latest_startups()) == 2


def test_startup_upsert_keeps_first_seen_run(db: Database) -> None:
    db.save_run(run("r1", T0, [scored("agrovisao.example", "AgroVisão", 60.0)]))
    db.save_run(
        run(
            "r2",
            T0 + timedelta(days=7),
            [scored("agrovisao.example", "AgroVisão", 75.0, tier="tier_1")],
        )
    )
    db.save_run(run("r0", T0 - timedelta(days=7), [scored("agrovisao.example", "AgroVisão", 10.0)]))

    with closing(sqlite3.connect(db.path)) as conn:
        row = conn.execute(
            "SELECT first_seen_run, last_seen_run, last_score, last_tier FROM startups"
        ).fetchone()
    # a late save of an older run must not roll the "last_*" columns back
    assert row == ("r1", "r2", 75.0, "tier_1")


def test_resaving_a_run_replaces_its_assessments(db: Database) -> None:
    db.save_run(run("r1", T0, [scored("agrovisao.example", "AgroVisão", 60.0)]))
    db.save_run(run("r1", T0, [scored("credito-neural.example", "Crédito Neural", 50.0)]))

    assert len(db.list_runs()) == 1
    assert [s.startup.id for s in db.latest_startups()] == ["credito-neural.example"]


def test_save_run_is_atomic(db: Database) -> None:
    duplicate = scored("agrovisao.example", "AgroVisão", 60.0)
    with pytest.raises(sqlite3.IntegrityError):
        db.save_run(run("r1", T0, [duplicate, duplicate]))  # same PK twice
    assert db.list_runs() == []
    assert db.latest_startups() == []


def test_close_releases_connection(tmp_path: Path) -> None:
    database = Database(tmp_path / "horizon.db")
    database.close()
    with pytest.raises(sqlite3.ProgrammingError):
        database.list_runs()
