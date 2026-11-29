"""In-memory fetcher for tests and the offline demo."""

from __future__ import annotations

from horizon.domain.models import Page


class FakeFetcher:
    def __init__(self, pages: dict[str, Page] | None = None) -> None:
        self._pages = pages or {}
        self.fetched: list[str] = []

    async def fetch(self, url: str) -> Page | None:
        self.fetched.append(url)
        return self._pages.get(url) or self._pages.get(url.rstrip("/"))
