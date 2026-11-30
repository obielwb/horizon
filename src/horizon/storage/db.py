"""SQLite persistence for runs, startups and their assessments (stdlib ``sqlite3``).

The full :class:`RunResult` is stored as JSON for exact replay; the columns next
to it exist only for querying (history, latest score per startup).
Schema changes are applied as numbered migrations tracked in ``PRAGMA user_version``.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Self

from horizon.domain.models import RunManifest, RunResult, ScoredStartup

# Each entry upgrades the schema by one version; never edit a released entry, append.
MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE runs (
        run_id        TEXT PRIMARY KEY,
        country       TEXT NOT NULL,
        model         TEXT NOT NULL,
        status        TEXT NOT NULL,
        started_at    TEXT NOT NULL,
        finished_at   TEXT,
        cost_usd      REAL NOT NULL DEFAULT 0,
        manifest_json TEXT NOT NULL,
        result_json   TEXT NOT NULL
    );
    CREATE INDEX idx_runs_started_at ON runs (started_at);

    CREATE TABLE startups (
        id             TEXT PRIMARY KEY,
        name           TEXT NOT NULL,
        domain         TEXT,
        country        TEXT,
        first_seen_run TEXT NOT NULL,
        last_seen_run  TEXT NOT NULL,
        last_score     REAL,
        last_tier      TEXT,
        updated_at     TEXT NOT NULL
    );

    CREATE TABLE assessments (
        run_id         TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
        startup_id     TEXT NOT NULL REFERENCES startups (id),
        weighted_score REAL NOT NULL,
        tier           TEXT NOT NULL,
        confidence     REAL NOT NULL,
        scored_json    TEXT NOT NULL,
        PRIMARY KEY (run_id, startup_id)
    );
    CREATE INDEX idx_assessments_startup ON assessments (startup_id);
    """,
)
SCHEMA_VERSION = len(MIGRATIONS)

_UPSERT_RUN = """
INSERT INTO runs (run_id, country, model, status, started_at, finished_at, cost_usd,
                  manifest_json, result_json)
VALUES (:run_id, :country, :model, :status, :started_at, :finished_at, :cost_usd,
        :manifest_json, :result_json)
ON CONFLICT (run_id) DO UPDATE SET
    country = excluded.country, model = excluded.model, status = excluded.status,
    started_at = excluded.started_at, finished_at = excluded.finished_at,
    cost_usd = excluded.cost_usd, manifest_json = excluded.manifest_json,
    result_json = excluded.result_json
"""

# first_seen_run is written once; the "last_*" columns only move forward in time.
_UPSERT_STARTUP = """
INSERT INTO startups (id, name, domain, country, first_seen_run, last_seen_run,
                      last_score, last_tier, updated_at)
VALUES (:id, :name, :domain, :country, :run_id, :run_id, :score, :tier, :seen_at)
ON CONFLICT (id) DO UPDATE SET
    name = excluded.name, domain = excluded.domain, country = excluded.country,
    last_seen_run = excluded.last_seen_run, last_score = excluded.last_score,
    last_tier = excluded.last_tier, updated_at = excluded.updated_at
WHERE excluded.updated_at >= startups.updated_at
"""

_INSERT_ASSESSMENT = """
INSERT INTO assessments (run_id, startup_id, weighted_score, tier, confidence, scored_json)
VALUES (:run_id, :startup_id, :score, :tier, :confidence, :scored_json)
"""

_LATEST_ASSESSMENTS = """
SELECT scored_json FROM (
    SELECT a.scored_json, a.weighted_score, r.country,
           ROW_NUMBER() OVER (
               PARTITION BY a.startup_id ORDER BY r.started_at DESC, r.rowid DESC
           ) AS recency
    FROM assessments AS a JOIN runs AS r ON r.run_id = a.run_id
)
WHERE recency = 1 AND (:country IS NULL OR lower(country) = lower(:country))
ORDER BY weighted_score DESC
"""


def _iso(moment: datetime) -> str:
    """UTC ISO-8601 text, so stored timestamps sort chronologically as strings."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).isoformat()


class Database:
    """Thin repository over one SQLite file. Use as a context manager to close it."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._conn = sqlite3.connect(path)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._migrate()

    def _migrate(self) -> None:
        current = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        if current > SCHEMA_VERSION:
            raise RuntimeError(
                f"{self.path} has schema v{current}, newer than supported v{SCHEMA_VERSION}"
            )
        for version, script in enumerate(MIGRATIONS[current:], start=current + 1):
            # executescript bypasses the implicit transaction, so make each step atomic.
            self._conn.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {version};\nCOMMIT;")

    @property
    def schema_version(self) -> int:
        return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

    def save_run(self, result: RunResult) -> None:
        """Insert or replace a run and its assessments in a single transaction."""
        manifest = result.manifest
        seen_at = _iso(manifest.finished_at or manifest.started_at)
        with self._conn:
            self._conn.execute(
                _UPSERT_RUN,
                {
                    "run_id": manifest.run_id,
                    "country": manifest.country,
                    "model": manifest.model,
                    "status": manifest.status,
                    "started_at": _iso(manifest.started_at),
                    "finished_at": _iso(manifest.finished_at) if manifest.finished_at else None,
                    "cost_usd": manifest.total_cost_usd,
                    "manifest_json": manifest.model_dump_json(),
                    "result_json": result.model_dump_json(),
                },
            )
            self._conn.execute("DELETE FROM assessments WHERE run_id = ?", (manifest.run_id,))
            for scored in result.startups:
                startup = scored.startup
                self._conn.execute(
                    _UPSERT_STARTUP,
                    {
                        "id": startup.id,
                        "name": startup.name,
                        "domain": startup.domain,
                        "country": startup.country or manifest.country,
                        "run_id": manifest.run_id,
                        "score": scored.weighted_score,
                        "tier": scored.tier,
                        "seen_at": seen_at,
                    },
                )
                self._conn.execute(
                    _INSERT_ASSESSMENT,
                    {
                        "run_id": manifest.run_id,
                        "startup_id": startup.id,
                        "score": scored.weighted_score,
                        "tier": scored.tier,
                        "confidence": scored.confidence,
                        "scored_json": scored.model_dump_json(),
                    },
                )

    def list_runs(self, limit: int = 20) -> list[RunManifest]:
        """Most recent runs first."""
        rows = self._conn.execute(
            "SELECT manifest_json FROM runs ORDER BY started_at DESC, rowid DESC LIMIT ?",
            (limit,),
        )
        return [RunManifest.model_validate_json(row[0]) for row in rows]

    def load_run(self, run_id: str) -> RunResult | None:
        row = self._conn.execute(
            "SELECT result_json FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        return RunResult.model_validate_json(row[0]) if row else None

    def latest_startups(self, country: str | None = None) -> list[ScoredStartup]:
        """Each startup's most recent assessment, best score first.

        ``country`` filters on the country of the run that produced the assessment.
        """
        rows = self._conn.execute(_LATEST_ASSESSMENTS, {"country": country})
        return [ScoredStartup.model_validate_json(row[0]) for row in rows]

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
