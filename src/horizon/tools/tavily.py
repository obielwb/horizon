"""Tavily web search provider.

Responses are stored in an on-disk JSON cache keyed by ``(query, max_results)``,
so a live run can be replayed later with ``offline=True`` (no key, no network).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import httpx
import structlog
from pydantic import TypeAdapter, ValidationError
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)
from tenacity.wait import wait_base

from horizon.domain.models import SearchResult
from horizon.tools.cache import DiskCache
from horizon.tools.search_base import SearchError

TAVILY_URL = "https://api.tavily.com/search"
MAX_CONCURRENT_REQUESTS = 4
MAX_ATTEMPTS = 4

log = structlog.get_logger(__name__)
_RESULTS = TypeAdapter(list[SearchResult])


def cache_key(query: str, max_results: int) -> str:
    """Stable cache key for one search request."""
    return hashlib.sha256(json.dumps([query, max_results]).encode()).hexdigest()


def _is_retryable(exc: BaseException) -> bool:
    """Retry rate limits, server errors and network failures; never auth errors."""
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or status >= 500
    return isinstance(exc, httpx.TransportError)


def _log_retry(state: RetryCallState) -> None:
    error = state.outcome.exception() if state.outcome else None
    log.warning("tavily.retry", attempt=state.attempt_number, error=repr(error))


def parse_results(data: Any, limit: int) -> list[SearchResult]:
    """Map a Tavily ``/search`` response body to :class:`SearchResult` objects."""
    if not isinstance(data, dict):
        raise SearchError("unexpected Tavily response: body is not a JSON object")
    results: list[SearchResult] = []
    for item in data.get("results") or []:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        results.append(
            SearchResult(
                url=str(item["url"]),
                title=str(item.get("title") or ""),
                content=str(item.get("content") or ""),
                score=float(item.get("score") or 0.0),
            )
        )
    return results[:limit]


class TavilySearch:
    """:class:`~horizon.tools.search_base.SearchProvider` backed by the Tavily REST API."""

    name = "tavily"
    #: Backoff between retries; tests swap in ``tenacity.wait_none()``.
    retry_wait: wait_base = wait_exponential_jitter(initial=1, max=20)

    def __init__(
        self,
        api_key: str | None,
        *,
        cache_dir: Path | None = None,
        offline: bool = False,
        timeout_s: float = 20.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key and not offline:
            raise SearchError("TAVILY_API_KEY is not set (use offline mode to replay the cache)")
        self._api_key = api_key
        self.offline = offline
        self.timeout_s = timeout_s
        self._cache = DiskCache(cache_dir) if cache_dir else None
        self._client = client or httpx.AsyncClient(timeout=timeout_s)
        self._owns_client = client is None
        self._slots = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

    async def search(self, query: str, *, max_results: int = 8) -> list[SearchResult]:
        key = cache_key(query, max_results)
        cached = self._cache_get(key)
        if cached is not None:
            log.debug("tavily.cache_hit", query=query)
            return cached
        if self.offline:
            log.warning("tavily.offline_cache_miss", query=query)
            return []
        results = await self._search_live(query, max_results)
        if self._cache:
            self._cache.put(key, _RESULTS.dump_json(results).decode())
        log.info("tavily.search", query=query, results=len(results))
        return results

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

    def _cache_get(self, key: str) -> list[SearchResult] | None:
        raw = self._cache.get(key) if self._cache else None
        if raw is None:
            return None
        try:
            return _RESULTS.validate_json(raw)
        except ValidationError:
            log.warning("tavily.cache_corrupt", key=key)
            return None

    async def _search_live(self, query: str, max_results: int) -> list[SearchResult]:
        payload = {
            "query": query,
            "max_results": max_results,
            "search_depth": "advanced",
            "include_raw_content": False,
            "topic": "general",
        }
        retrying = AsyncRetrying(
            stop=stop_after_attempt(MAX_ATTEMPTS),
            wait=self.retry_wait,
            retry=retry_if_exception(_is_retryable),
            before_sleep=_log_retry,
            reraise=True,
        )
        try:
            response: httpx.Response = await retrying(self._post, payload)
            data = response.json()
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if status in (401, 403):
                raise SearchError(f"Tavily rejected the API key (HTTP {status})") from e
            raise SearchError(f"Tavily request failed (HTTP {status})") from e
        except httpx.TransportError as e:
            raise SearchError(f"Tavily unreachable: {e!r}") from e
        except ValueError as e:  # body was not JSON
            raise SearchError("Tavily returned a non-JSON body") from e
        return parse_results(data, max_results)

    async def _post(self, payload: dict[str, Any]) -> httpx.Response:
        """One HTTP attempt; raises ``HTTPStatusError`` on non-2xx so tenacity can decide."""
        async with self._slots:
            response = await self._client.post(
                TAVILY_URL,
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
                timeout=self.timeout_s,
            )
        response.raise_for_status()
        return response
