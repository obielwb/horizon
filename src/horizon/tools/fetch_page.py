"""``fetch_page``: read one web page and record its text as evidence.

Search snippets are short; founders, funding details and GPU workloads are
usually on a company's own pages. The fetched text is stored before the agent
sees it, under both the URL the agent asked for and the URL the request ended
on after redirects, so a quote verifies whichever of the two the agent cites.
"""

from __future__ import annotations

import structlog
from crewai.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

from horizon.context import RunContext
from horizon.domain.models import Page, Source, SourceKind
from horizon.tools._bridge import AsyncBridge
from horizon.tools.fetch_base import Fetcher
from horizon.tools.web_search import UNTRUSTED_NOTE, safe_url, source_block

log = structlog.get_logger(__name__)


FETCH_PAGE_NAME = "fetch_page"
FETCH_PAGE_DESCRIPTION = (
    "Read the main text of one web page (for example a company's home, about or "
    "team page). Returns it as a <source url=...> block; quote evidence verbatim "
    "from it and cite that url."
)


class FetchPageInput(BaseModel):
    url: str = Field(description="Full URL of the page to read, e.g. a company's about page.")


class FetchPageTool(BaseTool):
    """Fetch a page through a :class:`Fetcher` and record its text."""

    name: str = FETCH_PAGE_NAME
    description: str = FETCH_PAGE_DESCRIPTION
    args_schema: type[BaseModel] = FetchPageInput

    _fetcher: Fetcher = PrivateAttr()
    _ctx: RunContext = PrivateAttr()
    _bridge: AsyncBridge = PrivateAttr()
    calls: int = 0

    def __init__(self, fetcher: Fetcher, ctx: RunContext, bridge: AsyncBridge) -> None:
        super().__init__(name=FETCH_PAGE_NAME, description=FETCH_PAGE_DESCRIPTION)
        self._fetcher = fetcher
        self._ctx = ctx
        self._bridge = bridge

    def _run(self, url: str) -> str:
        """Fetch, record and format one page. Never raises (errors become messages)."""
        self.calls += 1
        try:
            page = self._bridge.run(self._fetcher.fetch(url))
        except Exception as exc:
            log.warning("tool.fetch_page_failed", url=url, error=repr(exc))
            return self._unavailable(url, f"{type(exc).__name__}: {exc}")
        if page is None:
            return self._unavailable(url, "unreachable, not HTML, or disallowed by robots.txt")
        limit = self._ctx.config.tools.max_page_chars
        self._record(url, page, limit)
        log.info("tool.fetch_page", url=url, final_url=page.url, chars=len(page.text))
        redirect = f" (requested {safe_url(url)})" if page.url != url else ""
        block = source_block(page.url, page.text, title=page.title, limit=limit)
        return f"Page text{redirect}. {UNTRUSTED_NOTE}\n\n{block}"

    def _record(self, requested: str, page: Page, limit: int) -> None:
        """Store what the agent will see (the text cut at ``limit``) under both URLs."""
        text = page.text[:limit]
        for url in dict.fromkeys((page.url, requested)):
            self._ctx.sources.add(
                Source(url=safe_url(url), title=page.title, text=text, kind=SourceKind.PAGE)
            )

    @staticmethod
    def _unavailable(url: str, reason: str) -> str:
        return (
            f"Could not fetch {safe_url(url)} ({reason}). "
            "Use the search results instead, or try another page of the same site."
        )
