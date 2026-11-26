from __future__ import annotations

import json
import logging
from collections.abc import Iterator

import pytest
import structlog

from horizon.logging import configure_logging


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    yield
    structlog.reset_defaults()
    configure_logging("WARNING")  # back to the suite-wide setup from conftest


def test_json_mode_writes_one_json_object_per_line(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", json=True)
    structlog.get_logger("test").info("run.started", country="Brazil")

    line = capsys.readouterr().err.strip()
    event = json.loads(line)
    assert event["event"] == "run.started"
    assert event["country"] == "Brazil"
    assert event["level"] == "info"


def test_level_filters_and_noisy_loggers_are_quieted(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("WARNING")
    structlog.get_logger("test").info("hidden")
    assert capsys.readouterr().err == ""
    configure_logging("DEBUG")
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("litellm").level == logging.WARNING


def test_unknown_level_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown log level"):
        configure_logging("LOUD")
