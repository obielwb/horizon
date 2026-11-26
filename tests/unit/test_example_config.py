"""horizon.example.toml and .env.example must stay valid and in sync with the code."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from pydantic import BaseModel

from horizon.config import RunConfig, load_config
from horizon.domain.models import Dimension
from horizon.settings import Settings

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "horizon.example.toml"
ENV_EXAMPLE = ROOT / ".env.example"
PROVIDER_KEYS = {"OPENAI_API_KEY"}  # read by the model client, not Settings
CREWAI_KEYS = {"CREWAI_DISABLE_TELEMETRY", "OTEL_SDK_DISABLED", "CREWAI_TRACING_ENABLED"}


def _missing_keys(
    model: type[BaseModel], data: dict[str, object], text: str, prefix: str = ""
) -> list[str]:
    """Fields absent from ``data``. TOML has no null, so a field whose default is None
    counts as documented when the file shows it as a commented-out ``# name =`` line."""
    missing: list[str] = []
    for name, field in model.model_fields.items():
        if name not in data:
            if not (field.default is None and f"# {name} =" in text):
                missing.append(prefix + name)
            continue
        sub = field.annotation
        if isinstance(sub, type) and issubclass(sub, BaseModel):
            value = data[name]
            assert isinstance(value, dict)
            missing += _missing_keys(sub, value, text, prefix=f"{prefix}{name}.")
    return missing


def test_example_config_validates() -> None:
    assert EXAMPLE.exists()  # load_config silently falls back to defaults otherwise
    config = load_config(EXAMPLE)
    assert isinstance(config, RunConfig)
    assert set(config.scoring.weights) == set(Dimension)
    assert abs(sum(config.scoring.weights.values()) - 1.0) < 1e-9


def test_example_config_documents_every_field() -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    assert _missing_keys(RunConfig, tomllib.loads(text), text) == []


def test_missing_keys_flags_undocumented_fields() -> None:
    assert _missing_keys(RunConfig, {}, "") == [*RunConfig.model_fields]
    crew_only: dict[str, object] = {"crew": {"max_iter": 8}}
    missing = _missing_keys(RunConfig, crew_only, "# max_rpm = 30")
    assert "crew.max_rpm" not in missing
    assert {"crew.guardrail_max_retries", "crew.verbose"} <= set(missing)


def test_example_config_matches_defaults() -> None:
    """The example shows the defaults, so copying it unchanged changes nothing."""
    assert load_config(EXAMPLE) == RunConfig()


# --------------------------------------------------------------------------- .env.example


def _env_keys() -> set[str]:
    lines = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
    return {line.split("=", 1)[0] for line in lines if line and not line.startswith("#")}


def _settings_env_names() -> set[str]:
    names: set[str] = set()
    for name, field in Settings.model_fields.items():
        alias = field.validation_alias
        names.add(alias if isinstance(alias, str) else f"HORIZON_{name.upper()}")
    return names


def test_env_example_lists_exactly_the_existing_settings() -> None:
    documented = _env_keys() - PROVIDER_KEYS - CREWAI_KEYS
    assert documented == _settings_env_names()


def test_env_example_values_are_the_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _env_keys():
        monkeypatch.delenv(key, raising=False)
    from_example = Settings(_env_file=ENV_EXAMPLE)
    defaults = Settings(_env_file=None)
    secrets = {"tavily_api_key", "resend_api_key"}  # left blank in the example
    assert from_example.model_dump(exclude=secrets) == defaults.model_dump(exclude=secrets)
