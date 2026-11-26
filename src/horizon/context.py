"""Shared state for one crew run.

The agents' tools write every text they retrieve into :class:`SourceStore`;
the task guardrails then check each cited quote against it. A claim can only
survive if it quotes something the crew actually read.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from horizon.config import RunConfig
from horizon.domain.models import (
    RejectedCandidate,
    RelevanceVerdict,
    Source,
    SourceKind,
    Startup,
)


@dataclass
class SourceStore:
    """Every text the crew has retrieved, keyed by URL."""

    _by_url: dict[str, Source] = field(default_factory=dict)

    def add(self, source: Source) -> None:
        """Store ``source`` so the text kept for its URL only ever grows.

        A fetched page must not replace the search snippet a quote was already
        verified against, or that quote could no longer be audited from the
        run's output. When neither text contains the other, both are kept.
        """
        existing = self._by_url.get(source.url)
        if existing is None or existing.text in source.text:
            self._by_url[source.url] = source
        elif source.text not in existing.text:
            is_page = SourceKind.PAGE in (source.kind, existing.kind)
            self._by_url[source.url] = source.model_copy(
                update={
                    "text": f"{source.text}\n\n{existing.text}",
                    "title": source.title or existing.title,
                    "kind": SourceKind.PAGE if is_page else SourceKind.SEARCH,
                }
            )

    def get(self, url: str) -> Source | None:
        return self._by_url.get(url) or self._by_url.get(url.rstrip("/"))

    def all(self) -> list[Source]:
        return list(self._by_url.values())

    def __len__(self) -> int:
        return len(self._by_url)


@dataclass
class GroundingStats:
    """How many claims the guardrails removed, per task."""

    dropped_claims: dict[str, int] = field(default_factory=dict)

    def add(self, task: str, n: int) -> None:
        if n:
            self.dropped_claims[task] = self.dropped_claims.get(task, 0) + n

    @property
    def total(self) -> int:
        return sum(self.dropped_claims.values())


@dataclass
class RunContext:
    """Mutable state shared by the tools and the task guardrails of one run.

    Guardrails record their decisions here (which startups exist, which were
    accepted and why others were rejected), so the runner can assemble the
    final :class:`~horizon.domain.models.RunResult` without re-parsing prose.
    """

    country: str
    config: RunConfig
    sources: SourceStore = field(default_factory=SourceStore)
    stats: GroundingStats = field(default_factory=GroundingStats)
    startups: dict[str, Startup] = field(default_factory=dict)
    verdicts: dict[str, RelevanceVerdict] = field(default_factory=dict)
    accepted: list[str] = field(default_factory=list)
    rejected: list[RejectedCandidate] = field(default_factory=list)
