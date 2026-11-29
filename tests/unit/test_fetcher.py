from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
import respx
import trafilatura

from horizon.domain.models import Page
from horizon.tools.fetcher import HttpFetcher, extract_title, normalize_url, strip_tags

UA = "HorizonResearchBot/0.2 (+https://example.com/bot)"
SITE = "https://lumenhealth.example"

ARTICLE_HTML = """<!doctype html>
<html><head><title>Lumen Health &amp; IA | Sobre</title></head>
<body>
  <nav><a href="/">Início</a> <a href="/blog">Blog</a></nav>
  <article>
    <h1>Sobre a Lumen Health</h1>
    <p>A Lumen Health é uma startup de Belo Horizonte que treina modelos de visão
    computacional para triagem de exames de imagem em hospitais públicos.</p>
    <p>Fundada em 2021, a empresa processa mais de dois milhões de exames por mês
    em GPUs na nuvem e atende quarenta hospitais em Minas Gerais e São Paulo.</p>
    <p>O time de pesquisa publica seus resultados em conferências de imagem médica
    e mantém parcerias com universidades federais para validar os modelos.</p>
  </article>
  <footer>© 2026 Lumen Health</footer>
</body></html>"""

HTML_HEADERS = {"content-type": "text/html; charset=utf-8"}


@pytest.fixture
async def fetcher(tmp_path: Path) -> AsyncIterator[HttpFetcher]:
    async with HttpFetcher(user_agent=UA, cache_dir=tmp_path) as f:
        yield f


@pytest.fixture
def no_robots(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.get(f"{SITE}/robots.txt").respond(404)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("lumenhealth.example/sobre", "https://lumenhealth.example/sobre"),
        ("  HTTP://LumenHealth.example  ", "http://lumenhealth.example/"),
        ("https://lumenhealth.example/a?b=1#team", "https://lumenhealth.example/a?b=1"),
        ("//lumenhealth.example", "https://lumenhealth.example/"),
        ("ftp://lumenhealth.example/file", None),
        ("mailto:contato@lumenhealth.example", None),
        ("", None),
    ],
)
def test_normalize_url(raw: str, expected: str | None) -> None:
    assert normalize_url(raw) == expected


def test_strip_tags_drops_scripts_and_unescapes() -> None:
    html = "<p>Olá&nbsp;mundo</p><script>track()</script><style>p{}</style><!-- x --><b>IA</b>"
    assert strip_tags(html) == "Olá\xa0mundo\nIA"


def test_extract_title() -> None:
    assert extract_title(ARTICLE_HTML) == "Lumen Health & IA | Sobre"
    assert extract_title("<p>no title</p>") == ""


async def test_fetches_and_extracts_main_text(
    fetcher: HttpFetcher, respx_mock: respx.MockRouter, no_robots: respx.Route
) -> None:
    route = respx_mock.get(f"{SITE}/sobre").respond(200, text=ARTICLE_HTML, headers=HTML_HEADERS)

    page = await fetcher.fetch("lumenhealth.example/sobre")

    assert page is not None
    assert page.url == f"{SITE}/sobre"
    assert page.title == "Lumen Health & IA | Sobre"
    assert "dois milhões de exames" in page.text
    assert "Início" not in page.text  # navigation is boilerplate
    assert route.calls.last.request.headers["User-Agent"] == UA


async def test_falls_back_to_tag_stripping(
    fetcher: HttpFetcher,
    respx_mock: respx.MockRouter,
    no_robots: respx.Route,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trafilatura, "extract", lambda *a, **k: None)
    respx_mock.get(f"{SITE}/").respond(
        200,
        text="<html><body><h1>Lumen</h1><p>Triagem com IA</p></body></html>",
        headers=HTML_HEADERS,
    )
    page = await fetcher.fetch(SITE)
    assert page is not None
    assert page.text == "Lumen\nTriagem com IA"


async def test_truncates_text_to_max_chars(
    respx_mock: respx.MockRouter, no_robots: respx.Route
) -> None:
    respx_mock.get(f"{SITE}/sobre").respond(200, text=ARTICLE_HTML, headers=HTML_HEADERS)
    async with HttpFetcher(user_agent=UA, max_chars=40) as f:
        page = await f.fetch(f"{SITE}/sobre")
    assert page is not None
    assert len(page.text) == 40


async def test_follows_redirects_and_reports_final_url(
    fetcher: HttpFetcher, respx_mock: respx.MockRouter, no_robots: respx.Route
) -> None:
    respx_mock.get(f"{SITE}/old").respond(301, headers={"location": f"{SITE}/sobre"})
    respx_mock.get(f"{SITE}/sobre").respond(200, text=ARTICLE_HTML, headers=HTML_HEADERS)
    page = await fetcher.fetch(f"{SITE}/old")
    assert page is not None
    assert page.url == f"{SITE}/sobre"


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(404, text="not found", headers=HTML_HEADERS),
        httpx.Response(200, content=b"%PDF-1.7", headers={"content-type": "application/pdf"}),
        httpx.Response(200, text="<p>no type</p>"),
    ],
    ids=["http_error", "pdf", "missing_content_type"],
)
async def test_rejected_responses_return_none(
    response: httpx.Response,
    fetcher: HttpFetcher,
    respx_mock: respx.MockRouter,
    no_robots: respx.Route,
) -> None:
    respx_mock.get(f"{SITE}/doc").mock(return_value=response)
    assert await fetcher.fetch(f"{SITE}/doc") is None


async def test_transport_error_returns_none(
    fetcher: HttpFetcher, respx_mock: respx.MockRouter, no_robots: respx.Route
) -> None:
    respx_mock.get(f"{SITE}/slow").mock(side_effect=httpx.ReadTimeout("timed out"))
    assert await fetcher.fetch(f"{SITE}/slow") is None


async def test_unsupported_scheme_is_not_requested(
    fetcher: HttpFetcher, respx_mock: respx.MockRouter
) -> None:
    assert await fetcher.fetch("ftp://lumenhealth.example/report.pdf") is None
    assert not respx_mock.calls


async def test_robots_disallow_blocks_fetch(
    fetcher: HttpFetcher, respx_mock: respx.MockRouter
) -> None:
    respx_mock.get(f"{SITE}/robots.txt").respond(
        200, text="User-agent: HorizonResearchBot\nDisallow: /private\n"
    )
    private = respx_mock.get(f"{SITE}/private/team")
    public = respx_mock.get(f"{SITE}/sobre").respond(200, text=ARTICLE_HTML, headers=HTML_HEADERS)

    assert await fetcher.fetch(f"{SITE}/private/team") is None
    assert await fetcher.fetch(f"{SITE}/sobre") is not None
    assert not private.called
    assert public.called


async def test_robots_ignored_when_disabled(respx_mock: respx.MockRouter) -> None:
    robots = respx_mock.get(f"{SITE}/robots.txt").respond(200, text="User-agent: *\nDisallow: /\n")
    respx_mock.get(f"{SITE}/sobre").respond(200, text=ARTICLE_HTML, headers=HTML_HEADERS)
    async with HttpFetcher(user_agent=UA, respect_robots=False) as f:
        assert await f.fetch(f"{SITE}/sobre") is not None
    assert not robots.called


async def test_robots_fetched_once_per_host_and_unreachable_means_allowed(
    fetcher: HttpFetcher, respx_mock: respx.MockRouter
) -> None:
    robots = respx_mock.get(f"{SITE}/robots.txt").mock(side_effect=httpx.ConnectError("refused"))
    respx_mock.get(url__regex=rf"{SITE}/(a|b)").respond(
        200, text=ARTICLE_HTML, headers=HTML_HEADERS
    )
    pages = await asyncio.gather(fetcher.fetch(f"{SITE}/a"), fetcher.fetch(f"{SITE}/b"))
    assert all(pages)
    assert robots.call_count == 1


async def test_cache_replays_offline(
    tmp_path: Path, fetcher: HttpFetcher, respx_mock: respx.MockRouter, no_robots: respx.Route
) -> None:
    route = respx_mock.get(f"{SITE}/sobre").respond(200, text=ARTICLE_HTML, headers=HTML_HEADERS)
    live = await fetcher.fetch(f"{SITE}/sobre")
    async with HttpFetcher(user_agent=UA, cache_dir=tmp_path, offline=True) as offline:
        replayed = await offline.fetch("lumenhealth.example/sobre")
        missing = await offline.fetch(f"{SITE}/nunca-visto")
    assert isinstance(live, Page)
    assert replayed == live
    assert missing is None
    assert route.call_count == 1


async def test_limits_concurrency_per_host(respx_mock: respx.MockRouter) -> None:
    in_flight = peak = 0

    async def slow_page(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return httpx.Response(200, text=ARTICLE_HTML, headers=HTML_HEADERS)

    respx_mock.get(url__startswith=f"{SITE}/p").mock(side_effect=slow_page)
    async with HttpFetcher(user_agent=UA, respect_robots=False) as f:
        await asyncio.gather(*(f.fetch(f"{SITE}/p{i}") for i in range(6)))
    assert peak == 2


@pytest.mark.parametrize(
    "url",
    [
        "https://www.linkedin.com/in/someone",
        "linkedin.com/company/acme",
        "https://m.facebook.com/x",
    ],
)
async def test_denylisted_hosts_are_never_fetched(url: str) -> None:
    fetcher = HttpFetcher(user_agent="test-agent", respect_robots=False)
    with respx.mock(assert_all_called=False) as router:
        route = router.route()
        assert await fetcher.fetch(url) is None
        assert not route.called
    await fetcher.aclose()
