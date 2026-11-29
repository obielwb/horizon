"""In-memory search provider for tests and the offline demo."""

from __future__ import annotations

from collections.abc import Callable

from horizon.domain.models import SearchResult


class FakeSearch:
    """Returns canned results. ``results`` maps an exact query, or a callable
    ``query -> results``. Unknown queries return ``default``."""

    name = "fake"

    def __init__(
        self,
        results: dict[str, list[SearchResult]] | Callable[[str], list[SearchResult]] | None = None,
        *,
        default: list[SearchResult] | None = None,
    ) -> None:
        self._results = results or {}
        self._default = default or []
        self.queries: list[str] = []

    async def search(self, query: str, *, max_results: int = 8) -> list[SearchResult]:
        self.queries.append(query)
        if callable(self._results):
            found = self._results(query)
        else:
            found = self._results.get(query, self._default)
        return found[:max_results]
