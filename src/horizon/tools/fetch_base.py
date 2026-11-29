"""Page fetcher interface."""

from __future__ import annotations

from typing import Protocol

from horizon.domain.models import Page


class Fetcher(Protocol):
    async def fetch(self, url: str) -> Page | None:
        """Fetch a URL and return its main text, or ``None`` when it cannot be
        fetched (disallowed by robots.txt, non-HTML, HTTP error, timeout)."""
        ...
