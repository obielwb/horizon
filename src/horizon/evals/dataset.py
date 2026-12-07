"""Golden dataset: hand-labelled companies the crew is evaluated against.

One JSON object per line (see ``evals/datasets/golden.jsonl``). Labels start as
drafts (``verified: false``) and only count as ground truth once a human has
checked them against the company's own website.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, field_validator

from horizon.domain.models import Model

GpuRelevance = Literal["high", "medium", "low", "none"]

# Country spellings that should compare equal (manifest vs dataset).
_COUNTRY_ALIASES = {"brasil": "brazil", "mexico": "mexico", "méxico": "mexico"}


def normalize_country(country: str) -> str:
    folded = fold_text(country)
    return _COUNTRY_ALIASES.get(folded, folded)


def normalize_domain(value: str | None) -> str | None:
    """``https://www.Foo.com.br/about`` -> ``foo.com.br``. ``None`` for empty input."""
    if not value:
        return None
    host = value.strip().lower()
    host = re.sub(r"^[a-z][a-z0-9+.-]*://", "", host)
    host = host.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    host = host.rsplit("@", 1)[-1].split(":", 1)[0].rstrip(".")
    host = host.removeprefix("www.")
    return host or None


def fold_text(text: str) -> str:
    """Casefold and strip accents: "México" -> "mexico"."""
    stripped = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in stripped if not unicodedata.combining(c))
    return stripped.casefold().strip()


class GoldenItem(Model):
    """One labelled company."""

    name: str
    domain: str = Field(description="Primary registered domain, e.g. 'tractian.com'.")
    country: str
    is_ai_startup: bool = Field(
        description="True if AI/ML is the core of the product (not just a feature)."
    )
    gpu_relevance: GpuRelevance = Field(
        default="none", description="How GPU-heavy the company's AI workload plausibly is."
    )
    aliases: list[str] = Field(default_factory=list)
    notes: str = ""
    verified: bool = Field(
        default=False, description="True only after a human checked the label by hand."
    )

    @field_validator("domain")
    @classmethod
    def _normalize_domain(cls, v: str) -> str:
        normalized = normalize_domain(v)
        if normalized is None:
            raise ValueError("domain must not be empty")
        return normalized

    @property
    def names(self) -> list[str]:
        return [self.name, *self.aliases]


class DatasetError(ValueError):
    """Raised when a golden dataset file cannot be parsed."""


def load_dataset(path: Path | str) -> list[GoldenItem]:
    """Load a JSONL golden set. Blank lines and ``//`` comment lines are skipped."""
    items: list[GoldenItem] = []
    seen: set[tuple[str, str]] = set()
    text = Path(path).read_text(encoding="utf-8")
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        try:
            item = GoldenItem.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as e:
            raise DatasetError(f"{path}:{lineno}: {e}") from e
        key = (normalize_country(item.country), item.domain)
        if key in seen:
            raise DatasetError(f"{path}:{lineno}: duplicate domain {item.domain!r}")
        seen.add(key)
        items.append(item)
    return items
