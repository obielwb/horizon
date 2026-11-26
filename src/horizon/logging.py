"""Structured logging setup (structlog over the stdlib).

Console output for humans by default; one JSON object per line for CI and
production. Logs go to stderr so CLI output on stdout stays clean.
"""

from __future__ import annotations

import logging
import sys

import structlog

NOISY_LOGGERS = ("litellm", "LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "httpx", "httpcore")


class _Stderr:
    """Resolves ``sys.stderr`` on every write, so redirecting or replacing it later
    (pytest capture, Typer's CliRunner) never leaves loggers on a closed stream."""

    def write(self, text: str) -> int:
        return sys.stderr.write(text)

    def flush(self) -> None:
        sys.stderr.flush()

    def isatty(self) -> bool:
        return sys.stderr.isatty()


def configure_logging(level: str = "INFO", json: bool = False) -> None:
    """Configure structlog and the stdlib root logger; safe to call repeatedly."""
    numeric = logging.getLevelNamesMapping().get(level.upper())
    if numeric is None:
        raise ValueError(f"unknown log level: {level!r}")

    stream = _Stderr()
    logging.basicConfig(format="%(message)s", stream=stream, level=numeric, force=True)
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(max(numeric, logging.WARNING))

    renderer: structlog.typing.Processor = (
        structlog.processors.JSONRenderer()
        if json
        else structlog.dev.ConsoleRenderer(
            colors=sys.stderr.isatty(),
            # Locals of a crew run are huge object graphs; rendering them takes minutes.
            exception_formatter=structlog.dev.RichTracebackFormatter(show_locals=False),
        )
    )
    processors: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
    ]
    if json:
        processors.append(structlog.processors.format_exc_info)
    processors.append(renderer)

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(numeric),
        logger_factory=structlog.PrintLoggerFactory(file=stream),  # type: ignore[arg-type]
        cache_logger_on_first_use=False,
    )
