"""CrewAI's project entry points (``crewai run``, ``crewai train``, ``crewai replay``,
``crewai test``).

``crewai run`` is the same as ``horizon run``: it goes through the CLI, so it
gets the config file, the budget cap, the reports and the run history. The
other commands drive CrewAI's own tooling on a live crew for one country (the
first one in ``horizon.toml``) with the inputs a real run would use.
"""

from __future__ import annotations

import sys
from pathlib import Path

from crewai import Crew

from horizon.config import load_config
from horizon.context import RunContext
from horizon.crew import Horizon
from horizon.runner import crew_inputs
from horizon.settings import get_settings


def _usage(command: str, args: str) -> None:
    if len(sys.argv) < 1 + args.count("<"):
        raise SystemExit(f"usage: {command} {args}")


def _live_crew() -> tuple[Crew, dict[str, str]]:
    """A crew wired to the live model, Tavily and the web, plus its inputs."""
    from horizon.cli import live_setup_factory

    settings = get_settings()
    config = load_config(Path("horizon.toml"))
    country = config.countries[0]
    setup = live_setup_factory(config, settings)()
    ctx = RunContext(country=country, config=config)
    crew = Horizon(ctx, setup.llm, setup.search, setup.fetcher).crew()
    return crew, crew_inputs(country, config)


def run() -> None:
    """``crewai run``: a full run through the Horizon CLI (same flags as ``horizon run``)."""
    from horizon.cli import app

    app(["run", *sys.argv[1:]])


def train() -> None:
    """``crewai train <iterations> <filename>``: collect human feedback on the agents."""
    _usage("train", "<iterations> <filename>")
    crew, inputs = _live_crew()
    crew.train(n_iterations=int(sys.argv[1]), filename=sys.argv[2], inputs=inputs)


def replay() -> None:
    """``crewai replay <task_id>``: re-run the crew from a task of the last run."""
    _usage("replay", "<task_id>")
    crew, _ = _live_crew()
    crew.replay(task_id=sys.argv[1])


def test() -> None:
    """``crewai test <iterations> <eval_model>``: CrewAI's own scoring of task outputs.

    Horizon's evals (``horizon eval``) measure what matters here (discovery
    recall, gate precision, citation validity); this is CrewAI's generic check.
    """
    _usage("test", "<iterations> <eval_model>")
    crew, inputs = _live_crew()
    crew.test(n_iterations=int(sys.argv[1]), eval_llm=sys.argv[2], inputs=inputs)
