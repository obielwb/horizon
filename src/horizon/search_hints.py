"""Suggested web searches for the discovery agent. Deterministic, no LLM.

The discovery agent still decides what to search, but it starts from these
hints (passed in as ``{search_hints}``): native-language queries, AI topics,
the configured VC portfolios and sectors. Without them v1's searches were
irreproducible and occasionally off-topic; the templates make the intended
search space explicit and reviewable.
"""

from __future__ import annotations

from itertools import chain, zip_longest

from horizon.config import RunConfig

_AI_TOPICS = (
    "artificial intelligence startup",
    "machine learning startup funding",
    "generative AI startup",
    "computer vision startup",
    "deep learning startup series A",
)

# Local-language name of the country, for native-language queries.
_LOCAL_NAMES = {
    "brazil": "Brasil",
    "mexico": "México",
    "peru": "Perú",
}


def _native_queries(country: str) -> list[str]:
    """Queries in Portuguese for Brazil and Spanish elsewhere in Latin America.

    Local press and startup directories rarely publish in English, so these
    reach companies that English queries miss.
    """
    local = _LOCAL_NAMES.get(country.casefold(), country)
    if country.casefold() == "brazil":
        return [
            f"startup de inteligência artificial {local}",
            f"startup de IA recebe investimento {local}",
        ]
    return [
        f"startup de inteligencia artificial {local}",
        f"startup de IA recibe inversión {local}",
    ]


def _dedupe_key(query: str) -> str:
    return " ".join(query.casefold().split())


def plan_queries(country: str, config: RunConfig) -> list[str]:
    """Search queries for ``country``, at most ``config.search.queries_per_country``.

    The template groups (native language, AI topics, VC portfolios, sectors)
    are interleaved round-robin before the cap, so a small query budget still
    covers every discovery angle instead of spending it all on the first group.
    """
    groups = [
        _native_queries(country),
        [f"{topic} {country}" for topic in _AI_TOPICS],
        [f"{vc} portfolio AI {country}" for vc in config.vcs],
        [f"{sector} AI startup {country}" for sector in config.sectors],
    ]
    interleaved = (q for q in chain.from_iterable(zip_longest(*groups)) if q is not None)

    queries: list[str] = []
    seen: set[str] = set()
    for query in interleaved:
        key = _dedupe_key(query)
        if key not in seen:
            seen.add(key)
            queries.append(query)
    return queries[: config.search.queries_per_country]
