"""Search provider interface."""

from __future__ import annotations

from typing import Protocol

from horizon.domain.models import SearchResult


class SearchProvider(Protocol):
    name: str

    async def search(self, query: str, *, max_results: int = 8) -> list[SearchResult]:
        """Return web results with URL, title and extracted content.

        Implementations must not raise on "no results"; they return ``[]``.
        Transport errors may raise :class:`SearchError`.
        """
        ...


class SearchError(RuntimeError):
    pass
