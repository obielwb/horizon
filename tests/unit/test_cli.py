from __future__ import annotations

import csv
import sys
import types
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import structlog
from typer.testing import CliRunner

import horizon.tools.fetcher as fetcher_module
import horizon.tools.tavily as tavily_module
from horizon import __version__, cli
from horizon.config import RunConfig
from horizon.domain.models import Citation, MarketFinding, MarketReport, RunResult
from horizon.settings import Settings
from tests.unit._run_result_factory import run_result

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Run every CLI test in an empty directory with no keys and local paths."""
    monkeypatch.chdir(tmp_path)  # no .env, no horizon.toml
    for key in ("TAVILY_API_KEY", "RESEND_API_KEY", "HORIZON_MODEL", "HORIZON_MAX_USD"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HORIZON_DB_PATH", str(tmp_path / "db" / "horizon.db"))
    monkeypatch.setenv("HORIZON_CACHE_DIR", str(tmp_path / "cache"))
    yield tmp_path
    structlog.reset_defaults()  # commands call configure_logging; don't leak it


# --------------------------------------------------------------------------- fakes


@dataclass
class FakeClient:
    """Stands in for TavilySearch / HttpFetcher: records its arguments and aclose()."""

    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    closed: bool = False
    name: str = "fake"

    async def aclose(self) -> None:
        self.closed = True


@dataclass
class CrewSpy:
    """Stands in for ``horizon.runner.run_crew``: records calls, returns canned results."""

    status: str = "success"
    market: MarketReport | None = None
    error: Exception | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def countries(self) -> list[str]:
        return [c["country"] for c in self.calls]

    def __call__(self, country: str, **kwargs: Any) -> RunResult:
        for client in (kwargs["search"], kwargs["fetcher"]):
            assert not getattr(client, "closed", False), "clients must stay open during the run"
        self.calls.append({"country": country, **kwargs})
        if self.error is not None:
            raise self.error
        result = run_result(
            status=self.status,  # type: ignore[arg-type]
            run_id=f"run-{country.lower()}",
            market=self.market,
        )
        result.manifest.country = country
        return result


@pytest.fixture
def crew(monkeypatch: pytest.MonkeyPatch) -> CrewSpy:
    """Replace the crew runner (written elsewhere) with a spy, via a stub module."""
    spy = CrewSpy()
    monkeypatch.setitem(sys.modules, "horizon.runner", types.SimpleNamespace(run_crew=spy))
    return spy


@pytest.fixture
def live(monkeypatch: pytest.MonkeyPatch, crew: CrewSpy) -> dict[str, list[Any]]:
    """Valid credentials, a stub ``build_llm`` and fake HTTP clients for live runs."""
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setattr(cli, "_missing_provider_keys", lambda model: [])
    built: dict[str, list[Any]] = {"llm": [], "search": [], "fetcher": []}

    def build_llm(settings: Settings) -> str:
        built["llm"].append(settings)
        return f"llm:{settings.model}"

    def fake(kind: str) -> Any:
        def make(*args: Any, **kwargs: Any) -> FakeClient:
            client = FakeClient(args, kwargs)
            built[kind].append(client)
            return client

        return make

    monkeypatch.setitem(sys.modules, "horizon.llm", types.SimpleNamespace(build_llm=build_llm))
    monkeypatch.setattr(tavily_module, "TavilySearch", fake("search"))
    monkeypatch.setattr(fetcher_module, "HttpFetcher", fake("fetcher"))
    return built


def test_version() -> None:
    result = runner.invoke(cli.app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"horizon {__version__}"


def test_help_lists_commands() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    for command in ("run", "report", "runs", "startups", "eval"):
        assert command in result.output


def test_offline_flag_is_gone() -> None:
    result = runner.invoke(cli.app, ["run", "--offline"])
    assert result.exit_code == 2  # usage error: the LLM is no longer replayed from a cache
    assert "No such option" in result.output


# --------------------------------------------------------------------------- credentials


def test_missing_tavily_key_fails_fast_with_friendly_message(crew: CrewSpy) -> None:
    result = runner.invoke(cli.app, ["run", "-c", "Brazil"])

    assert result.exit_code == 1
    assert "TAVILY_API_KEY is not set" in result.output
    assert "--demo" in result.output
    assert "--offline" not in result.output
    assert "Traceback" not in result.output
    assert crew.calls == []


def test_missing_provider_key_fails_fast(monkeypatch: pytest.MonkeyPatch, crew: CrewSpy) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setattr(cli, "_missing_provider_keys", lambda model: ["GEMINI_API_KEY"])

    result = runner.invoke(cli.app, ["run", "--model", "gemini/gemini-x"])

    assert result.exit_code == 1
    assert "'gemini/gemini-x' needs GEMINI_API_KEY" in result.output
    assert crew.calls == []


def test_check_credentials_passes_with_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setattr(cli, "_missing_provider_keys", lambda model: [])
    cli.check_credentials(Settings())  # no exception


def test_missing_provider_keys_uses_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm

    monkeypatch.setattr(
        litellm,
        "validate_environment",
        lambda model: {"keys_in_environment": False, "missing_keys": ["OPENAI_API_KEY"]},
    )
    assert cli._missing_provider_keys("gpt-4.1-mini") == ["OPENAI_API_KEY"]

    def boom(model: str) -> dict[str, Any]:
        raise RuntimeError("unknown provider")

    monkeypatch.setattr(litellm, "validate_environment", boom)
    assert cli._missing_provider_keys("weird/model") == []


# --------------------------------------------------------------------------- config


def test_build_run_config_applies_only_given_overrides(tmp_path: Path) -> None:
    toml = tmp_path / "horizon.toml"
    toml.write_text('countries = ["Chile"]\nvcs = ["Fictional VC"]\nmax_startups = 7\n')

    unchanged = cli.build_run_config(toml)
    assert (unchanged.countries, unchanged.vcs, unchanged.max_startups) == (
        ["Chile"],
        ["Fictional VC"],
        7,
    )
    assert unchanged.crew.verbose is False

    changed = cli.build_run_config(
        toml, countries=["Mexico", "Peru"], vcs=["A"], max_startups=3, verbose=True
    )
    assert changed.countries == ["Mexico", "Peru"]
    assert changed.vcs == ["A"]
    assert changed.max_startups == 3
    assert changed.crew.verbose is True


def test_verbose_override_keeps_other_crew_settings(tmp_path: Path) -> None:
    toml = tmp_path / "horizon.toml"
    toml.write_text("[crew]\nmax_iter = 3\nmax_rpm = 20\n")

    config = cli.build_run_config(toml, verbose=True)

    assert (config.crew.max_iter, config.crew.max_rpm, config.crew.verbose) == (3, 20, True)


def test_build_run_config_validates_overrides(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        cli.build_run_config(tmp_path / "missing.toml", max_startups=1000)


def test_build_settings_overrides(tmp_path: Path) -> None:
    settings = cli.build_settings(model="openai/gpt-x", max_usd=0.5, out=tmp_path / "out")
    assert (settings.model, settings.max_usd, settings.data_dir) == (
        "openai/gpt-x",
        0.5,
        tmp_path / "out",
    )


# --------------------------------------------------------------------------- live wiring


def test_run_wires_the_live_setup_into_the_crew(
    live: dict[str, list[Any]], crew: CrewSpy, tmp_path: Path
) -> None:
    (tmp_path / "custom.toml").write_text(
        'countries = ["Chile"]\nmax_startups = 9\n[tools]\nmax_page_chars = 5000\n'
    )
    args = ["run", "--config", "custom.toml", "-c", "Mexico", "-c", "Colombia", "--vc", "Fictional"]
    args += ["--max-startups", "4", "--model", "openai/gpt-x", "--max-usd", "0.25"]
    result = runner.invoke(cli.app, [*args, "--out", str(tmp_path / "out")])

    assert result.exit_code == 0, result.output
    assert crew.countries == ["Mexico", "Colombia"]
    call = crew.calls[0]
    config: RunConfig = call["config"]
    assert (config.countries, config.vcs, config.max_startups) == (
        ["Mexico", "Colombia"],
        ["Fictional"],
        4,
    )
    assert config.crew.verbose is False
    assert call["llm"] == "llm:openai/gpt-x"
    assert call["max_usd"] == 0.25
    assert [s.model for s in live["llm"]] == ["openai/gpt-x", "openai/gpt-x"]

    search, fetcher = live["search"][0], live["fetcher"][0]
    assert (call["search"], call["fetcher"]) == (search, fetcher)
    assert search.args == ("tvly-test",)
    assert search.kwargs == {"cache_dir": tmp_path / "cache" / "search"}
    assert fetcher.kwargs["cache_dir"] == tmp_path / "cache" / "pages"
    assert fetcher.kwargs["max_chars"] == 5000
    assert fetcher.kwargs["user_agent"] == Settings().user_agent
    assert "offline" not in search.kwargs and "offline" not in fetcher.kwargs


def test_each_country_gets_fresh_clients_that_are_closed(
    live: dict[str, list[Any]], crew: CrewSpy, tmp_path: Path
) -> None:
    result = runner.invoke(cli.app, ["run", "-c", "Chile", "-c", "Peru", "--out", str(tmp_path)])

    assert result.exit_code == 0, result.output
    clients = live["search"] + live["fetcher"]
    assert len(clients) == 4
    assert len({id(c) for c in clients}) == 4
    assert all(c.closed for c in clients)


def test_clients_are_closed_when_the_crew_crashes(
    live: dict[str, list[Any]], crew: CrewSpy, tmp_path: Path
) -> None:
    crew.error = RuntimeError("boom")

    result = runner.invoke(cli.app, ["run", "--out", str(tmp_path / "out")])

    assert result.exit_code == 1
    assert "Brazil: failed: RuntimeError: boom" in result.output
    assert all(c.closed for c in live["search"] + live["fetcher"])
    assert not (tmp_path / "out").exists()


def test_verbose_flag_lets_users_watch_the_agents(
    live: dict[str, list[Any]], crew: CrewSpy, tmp_path: Path
) -> None:
    result = runner.invoke(cli.app, ["run", "--verbose", "--out", str(tmp_path / "out")])

    assert result.exit_code == 0, result.output
    assert crew.calls[0]["config"].crew.verbose is True


def test_close_quietly_swallows_errors_and_skips_sync_objects() -> None:
    closed: list[str] = []

    class Broken:
        async def aclose(self) -> None:
            raise RuntimeError("event loop is closed")

    class Fine:
        async def aclose(self) -> None:
            closed.append("fine")

    cli.close_quietly(Broken(), object(), Fine())
    cli.close_quietly(object())  # nothing to close: no event loop needed

    assert closed == ["fine"]


# --------------------------------------------------------------------------- demo


def test_demo_uses_the_demo_setup_without_keys(
    monkeypatch: pytest.MonkeyPatch, crew: CrewSpy, tmp_path: Path
) -> None:
    setups: list[FakeClient] = []

    @dataclass
    class DemoSetup:
        llm: str
        search: FakeClient
        fetcher: FakeClient

    def build_demo(config: RunConfig) -> DemoSetup:
        setup = DemoSetup("demo-llm", FakeClient((), {}), FakeClient((), {}))
        setups.extend([setup.search, setup.fetcher])
        return setup

    demo = types.SimpleNamespace(DEMO_COUNTRY="Fictionland", build_demo=build_demo)
    monkeypatch.setitem(sys.modules, "horizon.demo", demo)

    result = runner.invoke(cli.app, ["run", "--demo", "-v", "--out", str(tmp_path / "out")])

    assert result.exit_code == 0, result.output
    assert crew.countries == ["Fictionland"]
    assert crew.calls[0]["llm"] == "demo-llm"
    assert crew.calls[0]["config"].crew.verbose is True
    assert all(c.closed for c in setups)


def test_run_demo_end_to_end(tmp_path: Path) -> None:
    out = tmp_path / "out"

    result = runner.invoke(cli.app, ["run", "--demo", "--out", str(out)])

    assert result.exit_code == 0, result.output
    (run_dir,) = [p for p in out.iterdir() if p.is_dir()]
    rows = list(csv.DictReader((run_dir / "startups.csv").open()))
    assert rows, "demo run should score at least one fictional startup"
    assert (run_dir / "report.html").read_text().startswith("<!DOCTYPE html>")
    assert (run_dir / "report.md").is_file()
    assert RunResult.model_validate_json((run_dir / "result.json").read_text()).startups


# --------------------------------------------------------------------------- run outputs


def test_run_writes_artifacts_db_and_summary(
    live: dict[str, list[Any]], crew: CrewSpy, tmp_path: Path
) -> None:
    out = tmp_path / "out"

    result = runner.invoke(cli.app, ["run", "-c", "Brazil", "--out", str(out)])

    assert result.exit_code == 0, result.output
    run_dir = out / "run-brazil"
    for name in ("result.json", "manifest.json", "report.md", "report.html", "startups.csv"):
        assert (run_dir / name).is_file()
    assert "Brazil: success" in result.output
    assert "market_findings" not in result.output  # no market report in this run
    assert "Pampa Robotics" in result.output
    assert str(run_dir / "report.md") in result.output
    assert not (run_dir / "email_preview.html").exists()  # no recipients configured

    listed = runner.invoke(cli.app, ["runs"])
    assert listed.exit_code == 0
    assert "run-brazil" in listed.output and "success" in listed.output


def test_run_summary_and_report_include_market_context(
    live: dict[str, list[Any]], crew: CrewSpy, tmp_path: Path
) -> None:
    crew.market = MarketReport(
        summary="Brazilian AI funding is concentrated in São Paulo.",
        findings=[
            MarketFinding(
                claim="AI startups raised more in 2025 than in 2024.",
                citation=Citation(
                    url="https://news.example.org/ai-2025", quote="raised more", verified=True
                ),
            )
        ],
    )

    result = runner.invoke(cli.app, ["run", "--out", str(tmp_path / "out")])

    assert result.exit_code == 0, result.output
    assert "market_findings=1" in result.output
    report = (tmp_path / "out" / "run-brazil" / "report.md").read_text()
    assert "## Market context" in report


@pytest.mark.parametrize(("status", "code"), [("budget_exceeded", 2), ("failed", 1)])
def test_run_exit_codes(
    status: str, code: int, live: dict[str, list[Any]], crew: CrewSpy, tmp_path: Path
) -> None:
    crew.status = status

    result = runner.invoke(cli.app, ["run", "--out", str(tmp_path / "out")])

    assert result.exit_code == code
    # partial results are still written
    assert (tmp_path / "out" / "run-brazil" / "report.md").is_file()


def test_exit_code_takes_the_worst_status() -> None:
    assert cli.exit_code([]) == 0
    assert cli.exit_code(["success", "success"]) == 0
    assert cli.exit_code(["success", "budget_exceeded"]) == 2
    assert cli.exit_code(["budget_exceeded", "failed"]) == 1


def test_run_writes_email_preview_without_send(
    live: dict[str, list[Any]], crew: CrewSpy, tmp_path: Path
) -> None:
    (tmp_path / "horizon.toml").write_text('recipients = ["team@horizon.example"]\n')

    result = runner.invoke(cli.app, ["run", "--out", str(tmp_path / "out")])

    assert result.exit_code == 0, result.output
    preview = tmp_path / "out" / "run-brazil" / "email_preview.html"
    assert preview.read_text().startswith("<!DOCTYPE html>")
    assert "dry-run preview" in result.output


def test_run_send_without_resend_key_fails(
    live: dict[str, list[Any]], crew: CrewSpy, tmp_path: Path
) -> None:
    (tmp_path / "horizon.toml").write_text('recipients = ["team@horizon.example"]\n')

    result = runner.invoke(cli.app, ["run", "--send", "--out", str(tmp_path / "out")])

    assert result.exit_code == 1
    assert "RESEND_API_KEY is not set" in result.output


# --------------------------------------------------------------------------- db commands


def _save(result: RunResult, db_path: Path) -> None:
    from horizon.storage.db import Database

    with Database(db_path) as db:
        db.save_run(result)


def test_report_rerenders_from_db(tmp_path: Path) -> None:
    _save(run_result(run_id="run-stored"), tmp_path / "db" / "horizon.db")

    result = runner.invoke(cli.app, ["report", "run-stored", "--out", str(tmp_path / "re")])

    assert result.exit_code == 0, result.output
    assert (tmp_path / "re" / "run-stored" / "report.md").is_file()


def test_report_unknown_run_fails(tmp_path: Path) -> None:
    result = runner.invoke(cli.app, ["report", "nope"])
    assert result.exit_code == 1
    assert "run 'nope' not found" in result.output


def test_startups_lists_latest_scores(tmp_path: Path) -> None:
    _save(run_result(run_id="run-stored"), tmp_path / "db" / "horizon.db")

    result = runner.invoke(cli.app, ["startups", "--country", "Brazil"])

    assert result.exit_code == 0, result.output
    assert result.output.index("Pampa Robotics") < result.output.index("Cafezal Vision")


def test_empty_db_messages() -> None:
    assert "No runs yet" in runner.invoke(cli.app, ["runs"]).output
    assert "No startups stored yet" in runner.invoke(cli.app, ["startups"]).output


# --------------------------------------------------------------------------- eval


def test_result_files_expands_run_dirs(tmp_path: Path) -> None:
    for run_id in ("a", "b"):
        (tmp_path / "runs" / run_id).mkdir(parents=True)
        (tmp_path / "runs" / run_id / "result.json").write_text("{}")
    single = tmp_path / "runs" / "a"

    assert cli.result_files([single]) == [single / "result.json"]
    assert cli.result_files([tmp_path / "runs"]) == [
        tmp_path / "runs" / "a" / "result.json",
        tmp_path / "runs" / "b" / "result.json",
    ]
    with pytest.raises(ValueError):
        cli.result_files([tmp_path])


def test_eval_loads_results_and_prints_markdown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import horizon.evals as evals

    seen: dict[str, Any] = {}
    monkeypatch.setattr(evals, "load_dataset", lambda path: ["golden"])

    def fake_evaluate(results: list[RunResult], dataset: list[str], **kwargs: Any) -> str:
        seen.update(results=results, dataset=dataset)
        return "report"

    monkeypatch.setattr(evals, "evaluate", fake_evaluate)
    monkeypatch.setattr(evals, "render_markdown", lambda report: "# Eval\n\nall good")

    stored = run_result(run_id="run-eval")
    run_dir = tmp_path / "runs" / "run-eval"
    run_dir.mkdir(parents=True)
    (run_dir / "result.json").write_text(stored.model_dump_json())
    dataset = tmp_path / "golden.jsonl"
    dataset.write_text("")

    args = ["eval", "--dataset", str(dataset), str(run_dir), "--out", str(tmp_path / "e.md")]
    result = runner.invoke(cli.app, args)

    assert result.exit_code == 0, result.output
    assert "# Eval" in result.output
    assert seen["results"] == [stored]
    assert seen["dataset"] == ["golden"]
    assert (tmp_path / "e.md").read_text() == "# Eval\n\nall good"
