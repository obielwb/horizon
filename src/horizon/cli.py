"""Command-line interface: ``horizon run | report | runs | startups | eval``.

Heavy modules (CrewAI, LiteLLM, HTTP clients) are imported inside the commands
that need them, so ``horizon --help`` stays fast.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Protocol

import structlog
import typer

from horizon import __version__
from horizon.config import RunConfig, load_config
from horizon.logging import configure_logging
from horizon.settings import Settings

if TYPE_CHECKING:
    from crewai.llms.base_llm import BaseLLM

    from horizon.domain.models import RunManifest, RunResult, ScoredStartup
    from horizon.tools.fetch_base import Fetcher
    from horizon.tools.search_base import SearchProvider

app = typer.Typer(
    name="horizon",
    help="Discover, verify and score Latin American AI startups for NVIDIA Inception.",
    no_args_is_help=True,
    add_completion=False,
)

log = structlog.get_logger(__name__)

EXIT_OK, EXIT_FAILED, EXIT_BUDGET = 0, 1, 2
STATUS_EXIT = {"success": EXIT_OK, "budget_exceeded": EXIT_BUDGET}


class CliError(Exception):
    """A user-facing problem: printed as one friendly line, exit code 1."""


def _fail(message: str) -> typer.Exit:
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    return typer.Exit(EXIT_FAILED)


# --------------------------------------------------------------------------- root


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"horizon {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    """Horizon: a crew of AI agents that finds and scores LatAm AI startups."""


# --------------------------------------------------------------------------- config


def build_run_config(
    config_path: Path,
    *,
    countries: list[str] | None = None,
    vcs: list[str] | None = None,
    max_startups: int | None = None,
    verbose: bool = False,
) -> RunConfig:
    """Load the TOML config and apply CLI overrides (only the ones given)."""
    config = load_config(config_path)
    overrides: dict[str, Any] = {}
    if countries:
        overrides["countries"] = countries
    if vcs:
        overrides["vcs"] = vcs
    if max_startups is not None:
        overrides["max_startups"] = max_startups
    if verbose:
        overrides["crew"] = config.crew.model_copy(update={"verbose": True})
    # Re-validate so CLI values get the same checks as the TOML file.
    return RunConfig.model_validate(config.model_copy(update=overrides).model_dump())


def build_settings(
    *, model: str | None = None, max_usd: float | None = None, out: Path | None = None
) -> Settings:
    overrides: dict[str, Any] = {}
    if model:
        overrides["model"] = model
    if max_usd is not None:
        overrides["max_usd"] = max_usd
    if out is not None:
        overrides["data_dir"] = out
    return Settings().model_copy(update=overrides)


def check_credentials(settings: Settings) -> None:
    """Fail fast, before any spend, when a live run is missing an API key."""
    if settings.tavily_api_key is None or not settings.tavily_api_key.get_secret_value():
        raise CliError(
            "TAVILY_API_KEY is not set. Add it to your environment or .env, "
            "or try `horizon run --demo` (no keys needed)."
        )
    missing = _missing_provider_keys(settings.model)
    if missing:
        raise CliError(
            f"model {settings.model!r} needs {', '.join(missing)}. "
            "Set it in your environment or .env, or pick another model with --model."
        )


def _missing_provider_keys(model: str) -> list[str]:
    try:
        import litellm

        report = litellm.validate_environment(model)
    except Exception:  # unknown provider or litellm internals: let the run decide
        return []
    if report.get("keys_in_environment"):
        return []
    return [str(k) for k in report.get("missing_keys", [])]


# --------------------------------------------------------------------------- crew setup


class CrewSetup(Protocol):
    """What the crew needs from the outside world: a model, web search and a fetcher."""

    @property
    def llm(self) -> BaseLLM | str: ...

    @property
    def search(self) -> SearchProvider: ...

    @property
    def fetcher(self) -> Fetcher: ...


SetupFactory = Callable[[], CrewSetup]


@dataclass(frozen=True)
class LiveSetup:
    llm: BaseLLM | str
    search: SearchProvider
    fetcher: Fetcher


def live_setup_factory(config: RunConfig, settings: Settings) -> SetupFactory:
    """Return a factory that builds a fresh LLM and fresh HTTP clients per country."""

    def build() -> CrewSetup:
        from horizon.llm import build_llm
        from horizon.tools.fetcher import HttpFetcher
        from horizon.tools.tavily import TavilySearch

        key = settings.tavily_api_key.get_secret_value() if settings.tavily_api_key else None
        return LiveSetup(
            llm=build_llm(settings),
            search=TavilySearch(key, cache_dir=settings.cache_dir / "search"),
            fetcher=HttpFetcher(
                user_agent=settings.user_agent,
                timeout_s=settings.http_timeout_s,
                cache_dir=settings.cache_dir / "pages",
                max_chars=config.tools.max_page_chars,
            ),
        )

    return build


def demo_setup_factory(config: RunConfig) -> SetupFactory:
    from horizon.demo import build_demo

    return lambda: build_demo(config)


def close_quietly(*resources: object) -> None:
    """Close every resource that has an async ``aclose``; never raise."""
    closers = [c for c in (getattr(r, "aclose", None) for r in resources) if callable(c)]
    if not closers:
        return

    async def close_all() -> None:
        for close in closers:
            try:
                await close()
            except Exception as exc:  # a client bound to a finished loop must not mask results
                log.debug("cli.close_failed", error=repr(exc))

    asyncio.run(close_all())


def run_country(
    country: str, build: SetupFactory, config: RunConfig, settings: Settings
) -> RunResult:
    """Run the crew for one country, then close that country's HTTP clients."""
    from horizon.runner import run_crew

    setup = build()
    try:
        return run_crew(
            country,
            config=config,
            llm=setup.llm,
            search=setup.search,
            fetcher=setup.fetcher,
            max_usd=settings.max_usd,
        )
    finally:
        close_quietly(setup.search, setup.fetcher)


# --------------------------------------------------------------------------- output


def _table(headers: list[str], rows: Iterable[list[str]], right: set[int] | None = None) -> str:
    data = [headers, *rows]
    widths = [max(len(row[i]) for row in data) for i in range(len(headers))]
    right = right or set()

    def fmt(row: list[str]) -> str:
        cells = [
            c.rjust(w) if i in right else c.ljust(w)
            for i, (c, w) in enumerate(zip(row, widths, strict=True))
        ]
        return "  ".join(cells).rstrip()

    return "\n".join(fmt(r) for r in data)


def _startup_rows(startups: list[ScoredStartup], limit: int | None = None) -> list[list[str]]:
    ordered = sorted(startups, key=lambda s: s.weighted_score, reverse=True)[:limit]
    return [
        [
            str(i),
            s.startup.name,
            s.startup.country or "",
            s.tier,
            f"{s.weighted_score:.1f}",
            f"{s.confidence:.2f}",
        ]
        for i, s in enumerate(ordered, start=1)
    ]


def summarize(result: RunResult, paths: dict[str, Path]) -> str:
    from horizon.report.render import run_duration_s

    m = result.manifest
    headline = (
        f"{m.country}: {m.status}  run={m.run_id}  cost=${m.total_cost_usd:.4f}  "
        f"duration={run_duration_s(result):.1f}s  scored={len(result.startups)}  "
        f"rejected={len(result.rejected)}"
    )
    if result.market is not None:
        headline += f"  market_findings={len(result.market.findings)}"
    lines = [headline]
    if m.error:
        lines.append(f"  error: {m.error}")
    if result.startups:
        headers = ["#", "Startup", "Country", "Tier", "Score", "Conf"]
        table = _table(headers, _startup_rows(result.startups, limit=10), right={0, 4, 5})
        lines.extend("  " + row for row in table.splitlines())
    lines.append("  artifacts:")
    lines.extend(f"    {path}" for path in paths.values())
    return "\n".join(lines)


def exit_code(statuses: Iterable[str]) -> int:
    codes = [STATUS_EXIT.get(s, EXIT_FAILED) for s in statuses]
    if EXIT_FAILED in codes:
        return EXIT_FAILED
    return max(codes, default=EXIT_OK)


def deliver(
    result: RunResult, settings: Settings, config: RunConfig, run_dir: Path, *, send: bool
) -> bool:
    """Email the report (dry-run preview unless ``send``). Returns False on failure."""
    from horizon.deliver.email import EmailSender
    from horizon.report.render import render_html, render_markdown

    if not config.recipients:
        if send:
            typer.secho("  --send given but no recipients in the config; skipping email.", err=True)
        return True
    key = settings.resend_api_key.get_secret_value() if settings.resend_api_key else None
    m = result.manifest
    subject = (
        f"Horizon: {len(result.startups)} AI startups in {m.country} ({m.started_at:%Y-%m-%d})"
    )
    try:
        outcome = EmailSender(key, settings.resend_from).send(
            to=config.recipients,
            subject=subject,
            html=render_html(result),
            text=render_markdown(result),
            dry_run=not send,
            out_path=run_dir / "email_preview.html",
        )
    except ValueError as exc:
        typer.secho(f"  email not sent: {exc}", fg=typer.colors.RED, err=True)
        return False
    if outcome.error:
        typer.secho(f"  email failed: {outcome.error}", fg=typer.colors.RED, err=True)
        return False
    if outcome.sent:
        typer.echo(
            f"  email sent to {len(config.recipients)} recipient(s) (id {outcome.message_id})"
        )
    else:
        typer.echo(f"  email dry-run preview: {outcome.preview_path} (use --send to deliver)")
    return True


# --------------------------------------------------------------------------- commands


@app.command()
def run(
    config_path: Annotated[Path, typer.Option("--config", help="TOML run config.")] = Path(
        "horizon.toml"
    ),
    country: Annotated[
        list[str] | None, typer.Option("--country", "-c", help="Country to research (repeatable).")
    ] = None,
    vc: Annotated[
        list[str] | None, typer.Option("--vc", help="VC firm to focus on (repeatable).")
    ] = None,
    max_startups: Annotated[int | None, typer.Option("--max-startups", min=1)] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Model id for every agent, e.g. gpt-4.1 or gpt-4.1-mini."),
    ] = None,
    max_usd: Annotated[
        float | None, typer.Option("--max-usd", min=0.0, help="Budget per country.")
    ] = None,
    demo: Annotated[
        bool, typer.Option("--demo", help="Offline demo with fictional companies; no keys.")
    ] = False,
    send: Annotated[
        bool, typer.Option("--send", help="Really send the email (default: dry-run).")
    ] = False,
    out: Annotated[Path | None, typer.Option("--out", help="Artifacts directory.")] = None,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Print each agent's reasoning and tool calls.")
    ] = False,
    json_logs: Annotated[bool, typer.Option("--json-logs", help="JSON log lines.")] = False,
    debug: Annotated[bool, typer.Option("--debug", help="Debug logging.")] = False,
) -> None:
    """Run the agent crew for each country and write the report artifacts."""
    configure_logging("DEBUG" if debug else "INFO", json=json_logs)
    try:
        config = build_run_config(
            config_path, countries=country, vcs=vc, max_startups=max_startups, verbose=verbose
        )
        settings = build_settings(model=model, max_usd=max_usd, out=out)
        if demo:
            from horizon.demo import DEMO_COUNTRY

            countries, build = [DEMO_COUNTRY], demo_setup_factory(config)
        else:
            check_credentials(settings)
            countries, build = config.countries, live_setup_factory(config, settings)
    except (CliError, ValueError) as exc:
        raise _fail(str(exc)) from exc

    statuses = [_run_and_publish(c, build, config, settings, send=send) for c in countries]
    raise typer.Exit(exit_code(statuses))


def _run_and_publish(
    country: str, build: SetupFactory, config: RunConfig, settings: Settings, *, send: bool
) -> str:
    from horizon.report.render import write_run_artifacts
    from horizon.storage.db import Database

    try:
        result = run_country(country, build, config, settings)
    except Exception as exc:  # the runner reports failures itself; this is the backstop
        typer.secho(
            f"{country}: failed: {type(exc).__name__}: {exc}", fg=typer.colors.RED, err=True
        )
        return "failed"
    paths = write_run_artifacts(result, settings.data_dir)
    with Database(settings.db_path) as db:
        db.save_run(result)
    typer.echo(summarize(result, paths))
    delivered = deliver(result, settings, config, paths["result"].parent, send=send)
    return result.manifest.status if delivered else "failed"


@app.command()
def report(
    run_id: Annotated[str, typer.Argument(help="Run ID, as shown by `horizon runs`.")],
    out: Annotated[Path | None, typer.Option("--out", help="Artifacts directory.")] = None,
) -> None:
    """Re-render a stored run's artifacts from the database."""
    from horizon.report.render import write_run_artifacts
    from horizon.storage.db import Database

    configure_logging("WARNING")
    settings = build_settings(out=out)
    with Database(settings.db_path) as db:
        result = db.load_run(run_id)
    if result is None:
        raise _fail(f"run {run_id!r} not found in {settings.db_path}")
    for path in write_run_artifacts(result, settings.data_dir).values():
        typer.echo(str(path))


@app.command()
def runs(limit: Annotated[int, typer.Option("--limit", "-n", min=1)] = 20) -> None:
    """List recent runs."""
    from horizon.storage.db import Database

    configure_logging("WARNING")
    with Database(build_settings().db_path) as db:
        manifests = db.list_runs(limit=limit)
    if not manifests:
        typer.echo("No runs yet. Try `horizon run --demo`.")
        return
    rows = [_run_row(m) for m in manifests]
    headers = ["Run ID", "Started", "Country", "Status", "Cost", "Startups"]
    typer.echo(_table(headers, rows, right={4, 5}))


def _run_row(m: RunManifest) -> list[str]:
    scored = m.counts.get("scored", m.counts.get("startups"))
    return [
        m.run_id,
        m.started_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M"),
        m.country,
        m.status,
        f"${m.total_cost_usd:.4f}",
        "-" if scored is None else str(scored),
    ]


@app.command()
def startups(
    country: Annotated[
        str | None, typer.Option("--country", "-c", help="Filter by country.")
    ] = None,
) -> None:
    """Show the latest score of every startup in the database."""
    from horizon.storage.db import Database

    configure_logging("WARNING")
    with Database(build_settings().db_path) as db:
        latest = db.latest_startups(country=country)
    if not latest:
        typer.echo("No startups stored yet.")
        return
    headers = ["#", "Startup", "Country", "Tier", "Score", "Conf"]
    typer.echo(_table(headers, _startup_rows(latest), right={0, 4, 5}))


@app.command(name="eval")
def eval_command(
    inputs: Annotated[
        list[Path], typer.Argument(help="Run directories or result.json files.", exists=True)
    ],
    dataset: Annotated[Path, typer.Option("--dataset", exists=True, dir_okay=False)] = Path(
        "evals/datasets/golden.jsonl"
    ),
    out: Annotated[Path | None, typer.Option("--out", help="Write the Markdown here.")] = None,
) -> None:
    """Score stored runs against the golden dataset."""
    from horizon.evals import evaluate, load_dataset
    from horizon.evals import render_markdown as render_eval

    configure_logging("WARNING")
    try:
        results = load_results(inputs)
    except (OSError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    markdown = render_eval(evaluate(results, load_dataset(dataset), dataset_path=str(dataset)))
    typer.echo(markdown)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown, encoding="utf-8")
        typer.echo(f"wrote {out}", err=True)


def result_files(inputs: Iterable[Path]) -> list[Path]:
    """Expand run directories (or a directory of runs) into result.json paths."""
    files: list[Path] = []
    for path in inputs:
        if path.is_file():
            files.append(path)
        elif (path / "result.json").is_file():
            files.append(path / "result.json")
        else:
            files.extend(sorted(path.glob("*/result.json")))
    if not files:
        raise ValueError("no result.json found in the given paths")
    return files


def load_results(inputs: Iterable[Path]) -> list[RunResult]:
    from horizon.domain.models import RunResult

    return [
        RunResult.model_validate_json(p.read_text(encoding="utf-8")) for p in result_files(inputs)
    ]
