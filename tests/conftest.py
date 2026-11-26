"""Shared fixtures: small run configs, source stores and fake crew wiring."""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

import pytest

# Keep CrewAI from phoning home during tests (it reads these at import time).
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from crewai.tasks.task_output import TaskOutput
from pydantic import BaseModel

from horizon.config import CrewConfig, RunConfig, SearchConfig, ToolsConfig
from horizon.context import RunContext, SourceStore
from horizon.domain.models import (
    Citation,
    SearchResult,
    Source,
    SourceKind,
    Startup,
)
from horizon.logging import configure_logging

configure_logging("WARNING")  # structlog's unconfigured default renders tracebacks with locals


@pytest.fixture
def config() -> RunConfig:
    return RunConfig(
        max_startups=3,
        search=SearchConfig(queries_per_country=6, results_per_query=5),
        tools=ToolsConfig(max_page_chars=2_000),
        crew=CrewConfig(max_iter=8, guardrail_max_retries=1),
    )


@pytest.fixture
def ctx(config: RunConfig) -> RunContext:
    return RunContext(country="Brazil", config=config)


def make_store(*sources: Source) -> SourceStore:
    store = SourceStore()
    for source in sources:
        store.add(source)
    return store


def page_source(url: str, text: str) -> Source:
    return Source(url=url, text=text, kind=SourceKind.PAGE)


def result(url: str, content: str, title: str = "") -> SearchResult:
    return SearchResult(url=url, title=title, content=content)


def startup(name: str = "Acme AI", *, citations: Iterable[Citation] = (), **kw: object) -> Startup:
    return Startup.model_validate(
        {"id": name.lower().replace(" ", "-"), "name": name, "citations": list(citations), **kw}
    )


def task_output(answer: BaseModel | dict[str, Any] | str, name: str = "task") -> TaskOutput:
    """A TaskOutput as CrewAI hands it to a guardrail: the agent's raw final answer."""
    if isinstance(answer, BaseModel):
        raw = answer.model_dump_json()
    elif isinstance(answer, dict):
        import json

        raw = json.dumps(answer)
    else:
        raw = answer
    return TaskOutput(description=name, name=name, raw=raw, agent="tester")
