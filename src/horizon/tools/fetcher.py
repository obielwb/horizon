"""Polite HTTP page fetcher with main-text extraction.

Politeness: honours robots.txt (one parse per origin), sends an identifying
User-Agent and caps concurrency per host. Pages are cached on disk by URL so a
live run can be replayed with ``offline=True``.
"""

from __future__ import annotations

import asyncio
import hashlib
import html as html_lib
import re
from collections import defaultdict
from pathlib import Path
from types import TracebackType
from typing import Self
from urllib.parse import urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx
import structlog
import trafilatura
from pydantic import ValidationError

from horizon.domain.models import Page
from horizon.tools.cache import DiskCache

MAX_CONCURRENT_PER_HOST = 2
HTML_CONTENT_TYPES = ("text/html", "application/xhtml+xml")

log = structlog.get_logger(__name__)

_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)
_NON_CONTENT_RE = re.compile(
    r"<(script|style|noscript|template)\b[^>]*>.*?</\1\s*>", re.IGNORECASE | re.DOTALL
)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_SPACES_RE = re.compile(r"[ \t\r\f\v]+")
_BLANK_LINES_RE = re.compile(r"\n\s*\n+")


# Sites whose terms forbid automated access. Never fetched, regardless of robots.txt;
# the pipeline may still read their public search-result snippets.
DENYLISTED_HOSTS: frozenset[str] = frozenset({"linkedin.com", "facebook.com", "instagram.com"})


def is_denylisted(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in DENYLISTED_HOSTS)


def normalize_url(raw: str) -> str | None:
    """Return a fetchable ``http(s)`` URL without fragment, or ``None``.

    Scheme-less input (``acme.ai/about``) defaults to ``https://``. URLs with
    other schemes or with credentials (``mailto:a@b.com``) are rejected.
    """
    url = raw.strip()
    if "://" not in url:
        url = "https://" + url.removeprefix("//")
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname or parts.username:
        return None
    return urlunsplit((scheme, parts.netloc.lower(), parts.path or "/", parts.query, ""))


def extract_title(html: str) -> str:
    match = _TITLE_RE.search(html)
    return " ".join(html_lib.unescape(match.group(1)).split()) if match else ""


def strip_tags(html: str) -> str:
    """Crude HTML-to-text fallback for pages trafilatura cannot handle."""
    text = _COMMENT_RE.sub(" ", _NON_CONTENT_RE.sub(" ", html))
    text = html_lib.unescape(_TAG_RE.sub("\n", text))
    text = _SPACES_RE.sub(" ", text)
    return _BLANK_LINES_RE.sub("\n", text).strip()


def extract_text(html: str) -> str:
    """Main article text via trafilatura, falling back to :func:`strip_tags`."""
    text = trafilatura.extract(html, include_comments=False, include_tables=False)
    return str(text) if text else strip_tags(html)


def _is_html(content_type: str) -> bool:
    return content_type.split(";", 1)[0].strip().lower() in HTML_CONTENT_TYPES


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


class HttpFetcher:
    """:class:`~horizon.tools.fetch_base.Fetcher` over ``httpx`` + ``trafilatura``.

    Never raises for an unreachable page: every failure is logged and becomes ``None``.
    """

    def __init__(
        self,
        *,
        user_agent: str,
        timeout_s: float = 20.0,
        cache_dir: Path | None = None,
        offline: bool = False,
        max_chars: int = 12_000,
        respect_robots: bool = True,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.user_agent = user_agent
        self.timeout_s = timeout_s
        self.offline = offline
        self.max_chars = max_chars
        self.respect_robots = respect_robots
        self._cache = DiskCache(cache_dir) if cache_dir else None
        self._client = client or httpx.AsyncClient(timeout=timeout_s)
        self._owns_client = client is None
        self._headers = {"User-Agent": user_agent, "Accept": "text/html,application/xhtml+xml"}
        # origin -> parsed robots.txt, or None when it could not be fetched (allow all)
        self._robots: dict[str, RobotFileParser | None] = {}
        self._robots_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._host_slots: defaultdict[str, asyncio.Semaphore] = defaultdict(
            lambda: asyncio.Semaphore(MAX_CONCURRENT_PER_HOST)
        )

    async def fetch(self, url: str) -> Page | None:
        normalized = normalize_url(url)
        if normalized is None:
            log.info("fetch.skipped", url=url, reason="unsupported_url")
            return None
        if is_denylisted(normalized):
            log.info("fetch.skipped", url=normalized, reason="denylisted_host")
            return None
        key = hashlib.sha256(normalized.encode()).hexdigest()
        cached = self._cache_get(key)
        if cached is not None:
            return cached
        if self.offline:
            log.warning("fetch.offline_cache_miss", url=normalized)
            return None
        page = await self._fetch_live(normalized)
        if page is not None and self._cache:
            self._cache.put(key, page.model_dump_json())
        return page

    async def aclose(self) -> None:
        """Close the HTTP client if this instance created it."""
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    def _cache_get(self, key: str) -> Page | None:
        raw = self._cache.get(key) if self._cache else None
        if raw is None:
            return None
        try:
            return Page.model_validate_json(raw)
        except ValidationError:
            log.warning("fetch.cache_corrupt", key=key)
            return None

    async def _fetch_live(self, url: str) -> Page | None:
        if not await self._allowed(url):
            log.info("fetch.skipped", url=url, reason="robots_disallowed")
            return None
        downloaded = await self._download_html(url)
        if downloaded is None:
            return None
        html, final_url = downloaded
        text = await asyncio.to_thread(extract_text, html)
        if not text:
            log.info("fetch.skipped", url=url, reason="no_text")
            return None
        log.debug("fetch.ok", url=final_url, chars=len(text))
        return Page(url=final_url, title=extract_title(html), text=text[: self.max_chars])

    async def _download_html(self, url: str) -> tuple[str, str] | None:
        """GET ``url`` (following redirects); return ``(html, final_url)`` or ``None``.

        Streams the response so non-HTML bodies are rejected from their headers
        without downloading them.
        """
        slot = self._host_slots[urlsplit(url).hostname or ""]
        try:
            async with (
                slot,
                self._client.stream(
                    "GET",
                    url,
                    headers=self._headers,
                    follow_redirects=True,
                    timeout=self.timeout_s,
                ) as response,
            ):
                if not response.is_success:
                    log.info("fetch.skipped", url=url, reason=f"http_{response.status_code}")
                    return None
                content_type = response.headers.get("content-type", "")
                if not _is_html(content_type):
                    log.info("fetch.skipped", url=url, reason="not_html", type=content_type)
                    return None
                await response.aread()
                return response.text, str(response.url)
        except httpx.HTTPError as e:
            log.info("fetch.skipped", url=url, reason=type(e).__name__)
            return None

    async def _allowed(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        origin = _origin(url)
        async with self._robots_locks[origin]:  # one robots.txt request per origin
            if origin not in self._robots:
                self._robots[origin] = await self._load_robots(origin)
        parser = self._robots[origin]
        return parser is None or parser.can_fetch(self.user_agent, url)

    async def _load_robots(self, origin: str) -> RobotFileParser | None:
        """Fetch and parse ``robots.txt``; ``None`` (allow all) if it is unavailable."""
        robots_url = f"{origin}/robots.txt"
        try:
            response = await self._client.get(
                robots_url, headers=self._headers, follow_redirects=True, timeout=self.timeout_s
            )
        except httpx.HTTPError as e:
            log.debug("fetch.robots_unavailable", url=robots_url, reason=type(e).__name__)
            return None
        if not response.is_success:
            return None
        parser = RobotFileParser(robots_url)
        parser.parse(response.text.splitlines())
        parser.modified()  # can_fetch() refuses everything until a check time is set
        return parser
