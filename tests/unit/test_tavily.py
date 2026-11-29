from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
import respx
from tenacity import wait_none

from horizon.domain.models import SearchResult
from horizon.tools.search_base import SearchError
from horizon.tools.tavily import TAVILY_URL, TavilySearch

QUERY = "startups de inteligência artificial em Curitiba"
TAVILY_BODY = {
    "query": QUERY,
    "results": [
        {
            "url": "https://news.example.com/visionagro-seed",
            "title": "VisionAgro levanta rodada seed",
            "content": "A VisionAgro, de Curitiba, usa visão computacional em lavouras.",
            "score": 0.91,
            "raw_content": None,
        },
        {"url": "https://blog.example.org/ia-pr", "title": None, "content": "IA no Paraná"},
        {"title": "result without url is dropped"},
    ],
}


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(TavilySearch, "retry_wait", wait_none())


@pytest.fixture
async def tavily(tmp_path: Path) -> AsyncIterator[TavilySearch]:
    async with TavilySearch("tvly-test", cache_dir=tmp_path) as search:
        yield search


async def test_maps_results_and_sends_expected_request(
    tavily: TavilySearch, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(TAVILY_URL).respond(json=TAVILY_BODY)

    results = await tavily.search(QUERY, max_results=5)

    assert results == [
        SearchResult(
            url="https://news.example.com/visionagro-seed",
            title="VisionAgro levanta rodada seed",
            content="A VisionAgro, de Curitiba, usa visão computacional em lavouras.",
            score=0.91,
        ),
        SearchResult(url="https://blog.example.org/ia-pr", title="", content="IA no Paraná"),
    ]
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer tvly-test"
    assert json.loads(request.content) == {
        "query": QUERY,
        "max_results": 5,
        "search_depth": "advanced",
        "include_raw_content": False,
        "topic": "general",
    }


async def test_results_are_truncated_to_max_results(
    tavily: TavilySearch, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(TAVILY_URL).respond(json=TAVILY_BODY)
    assert len(await tavily.search(QUERY, max_results=1)) == 1


async def test_cache_avoids_second_call_and_replays_offline(
    tmp_path: Path, tavily: TavilySearch, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(TAVILY_URL).respond(json=TAVILY_BODY)

    live = await tavily.search(QUERY)
    again = await tavily.search(QUERY)
    async with TavilySearch(None, cache_dir=tmp_path, offline=True) as offline:
        replayed = await offline.search(QUERY)

    assert route.call_count == 1
    assert live == again == replayed


async def test_cache_key_includes_max_results(
    tavily: TavilySearch, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(TAVILY_URL).respond(json=TAVILY_BODY)
    await tavily.search(QUERY, max_results=3)
    await tavily.search(QUERY, max_results=4)
    assert route.call_count == 2


async def test_offline_cache_miss_returns_empty_without_network(
    tmp_path: Path, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(TAVILY_URL)
    async with TavilySearch(None, cache_dir=tmp_path, offline=True) as search:
        assert await search.search("never searched before") == []
    assert not route.called


def test_missing_api_key_raises_when_live() -> None:
    with pytest.raises(SearchError, match="TAVILY_API_KEY"):
        TavilySearch(None)


@pytest.mark.parametrize("status", [401, 403])
async def test_auth_errors_raise_without_retry(
    status: int, tavily: TavilySearch, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(TAVILY_URL).respond(status_code=status)
    with pytest.raises(SearchError, match="API key"):
        await tavily.search(QUERY)
    assert route.call_count == 1


async def test_retries_rate_limit_and_transport_errors_then_succeeds(
    tavily: TavilySearch, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(TAVILY_URL).mock(
        side_effect=[
            httpx.Response(429),
            httpx.ConnectError("connection reset"),
            httpx.Response(502),
            httpx.Response(200, json=TAVILY_BODY),
        ]
    )
    results = await tavily.search(QUERY)
    assert route.call_count == 4
    assert len(results) == 2


async def test_gives_up_after_four_attempts(
    tavily: TavilySearch, respx_mock: respx.MockRouter
) -> None:
    route = respx_mock.post(TAVILY_URL).respond(status_code=503)
    with pytest.raises(SearchError, match="HTTP 503"):
        await tavily.search(QUERY)
    assert route.call_count == 4


async def test_failed_search_is_not_cached(
    tavily: TavilySearch, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(TAVILY_URL).mock(
        side_effect=[httpx.Response(400), httpx.Response(200, json=TAVILY_BODY)]
    )
    with pytest.raises(SearchError, match="HTTP 400"):
        await tavily.search(QUERY)
    assert len(await tavily.search(QUERY)) == 2


async def test_non_json_body_raises_search_error(
    tavily: TavilySearch, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(TAVILY_URL).respond(text="<html>gateway</html>")
    with pytest.raises(SearchError, match="non-JSON"):
        await tavily.search(QUERY)


async def test_limits_concurrent_requests_to_four(respx_mock: respx.MockRouter) -> None:
    in_flight = peak = 0

    async def slow_response(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return httpx.Response(200, json={"results": []})

    respx_mock.post(TAVILY_URL).mock(side_effect=slow_response)
    async with TavilySearch("tvly-test") as search:
        await asyncio.gather(*(search.search(f"query {i}") for i in range(10)))

    assert peak == 4
