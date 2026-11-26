"""Process-level settings: secrets and runtime knobs, read from env / .env.

Run-specific choices (countries, VCs, weights) live in :mod:`horizon.config`.
LLM provider keys (``OPENAI_API_KEY``...) are read by the model client
(CrewAI's ``LLM``) and never stored here.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="HORIZON_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    model: str = Field(
        default="gpt-4.1-mini",
        description="Model id used by every agent, as CrewAI's LLM accepts it.",
    )
    temperature: float = 0.0
    llm_timeout_s: float = 60.0
    max_usd: float = Field(default=2.0, description="Hard budget per run; aborts cleanly.")

    tavily_api_key: SecretStr | None = Field(default=None, validation_alias="TAVILY_API_KEY")
    resend_api_key: SecretStr | None = Field(default=None, validation_alias="RESEND_API_KEY")
    resend_from: str = Field(default="Horizon <onboarding@resend.dev>")

    data_dir: Path = Path("runs")
    cache_dir: Path = Field(
        default=Path(".cache/horizon"), description="Disk cache for search results and pages."
    )
    db_path: Path = Path("runs/horizon.db")

    user_agent: str = "HorizonResearchBot/0.2 (+https://github.com/obielwb/horizon)"
    http_timeout_s: float = 20.0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
