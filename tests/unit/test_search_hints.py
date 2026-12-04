from __future__ import annotations

from horizon.config import RunConfig, SearchConfig
from horizon.search_hints import plan_queries


def cfg(cap: int = 30, **kw: object) -> RunConfig:
    return RunConfig.model_validate({"search": SearchConfig(queries_per_country=cap), **kw})


def test_respects_the_query_cap() -> None:
    assert len(plan_queries("Brazil", cfg(5))) == 5


def test_brazil_gets_portuguese_queries() -> None:
    queries = plan_queries("Brazil", cfg())
    assert "startup de inteligência artificial Brasil" in queries
    assert not any("inteligencia artificial" in q for q in queries)


def test_other_countries_get_spanish_queries() -> None:
    assert "startup de inteligencia artificial México" in plan_queries("Mexico", cfg())
    assert "startup de inteligencia artificial Chile" in plan_queries("Chile", cfg())


def test_covers_vcs_and_sectors() -> None:
    queries = plan_queries("Colombia", cfg(vcs=["Kaszek"], sectors=["AgTech"]))
    assert "Kaszek portfolio AI Colombia" in queries
    assert "AgTech AI startup Colombia" in queries


def test_small_budget_still_covers_every_group() -> None:
    first_four = plan_queries("Brazil", cfg(4))
    assert first_four == [
        "startup de inteligência artificial Brasil",
        "artificial intelligence startup Brazil",
        "Kaszek portfolio AI Brazil",
        "FinTech AI startup Brazil",
    ]


def test_dedupes_case_and_whitespace_insensitively() -> None:
    queries = plan_queries("Peru", cfg(vcs=["Acme  VC", "acme vc"], sectors=[]))
    assert sum(q.casefold().startswith("acme") for q in queries) == 1
    assert len(queries) == len({" ".join(q.casefold().split()) for q in queries})


def test_is_deterministic() -> None:
    assert plan_queries("Argentina", cfg()) == plan_queries("Argentina", cfg())
