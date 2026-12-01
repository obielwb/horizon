from __future__ import annotations

import itertools

import pytest

from horizon.domain.models import Candidate, Citation
from horizon.guardrails._urls import company_domain, registered_domain
from horizon.guardrails.resolve import name_slug, normalize_name, resolve


def cand(
    name: str,
    website: str | None = None,
    *,
    quote: str = "a quote long enough to verify",
    url: str = "https://news.example/a",
    description: str = "",
    country: str | None = None,
) -> Candidate:
    return Candidate(
        name=name,
        website=website,
        description=description,
        country=country,
        evidence=[Citation(url=url, quote=quote, verified=True)],
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.acme.com.br/about", "acme.com.br"),
        ("https://blog.acme.io", "acme.io"),
        ("acme.mx", "acme.mx"),
        ("https://aurora-vision.example", "aurora-vision.example"),  # not on the PSL
        ("https://www.linkedin.com/company/acme", "linkedin.com"),
        ("not a url", None),
        ("", None),
    ],
)
def test_registered_domain(url: str, expected: str | None) -> None:
    assert registered_domain(url) == expected


@pytest.mark.parametrize(
    "url", ["https://linkedin.com/company/acme", "https://www.crunchbase.com/o/acme", None]
)
def test_company_domain_ignores_aggregators(url: str | None) -> None:
    assert company_domain(url) is None


@pytest.mark.parametrize(
    ("name", "normalized"),
    [
        ("Lumen Saúde AI Ltda.", "lumen saude ai"),
        ("Acme S.A. de C.V.", "acme"),
        ("Foo SAPI de CV", "foo"),
        ("Bar, Inc.", "bar"),
        ("Nuvem S/A", "nuvem"),
        ("Datos SAS", "datos"),
        ("Tupi Labs S.A.", "tupi labs"),
        ("  Café   Robótica  ", "cafe robotica"),
        ("Sasa", "sasa"),  # a name that merely ends in "sa" is untouched
    ],
)
def test_normalize_name(name: str, normalized: str) -> None:
    assert normalize_name(name) == normalized


def test_name_slug() -> None:
    assert name_slug("Lumen Saúde AI Ltda.") == "lumen-saude-ai"


def test_merges_mentions_sharing_a_domain_and_keeps_aliases() -> None:
    startups = resolve(
        [
            cand("Lumen Saúde AI", "https://lumensaude.example", quote="first quote here ok"),
            cand("LumenSaude", "https://www.lumensaude.example/en", quote="second quote ok"),
            cand("Lumen Saúde AI", "https://lumensaude.example", quote="third quote here ok"),
        ]
    )
    assert len(startups) == 1
    entity = startups[0]
    assert entity.id == entity.domain == "lumensaude.example"
    assert entity.name == "Lumen Saúde AI"  # most common spelling
    assert entity.aliases == ["LumenSaude"]
    assert len(entity.citations) == 3


def test_merges_near_identical_names_without_domains() -> None:
    startups = resolve([cand("Tupi Labs Ltda."), cand("Tupi Labs"), cand("TUPI LABS S.A.")])
    assert [s.id for s in startups] == ["tupi-labs"]


def test_does_not_merge_similar_names_with_conflicting_domains() -> None:
    startups = resolve([cand("Nova AI", "https://nova.ai"), cand("Nova AI", "https://nova.com.mx")])
    assert sorted(s.id for s in startups) == ["nova.ai", "nova.com.mx"]


def test_aggregator_links_never_become_a_website_or_merge_key() -> None:
    startups = resolve(
        [
            cand("Alpha Robotics", "https://www.linkedin.com/company/alpha"),
            cand("Beta Health", "https://www.linkedin.com/company/beta"),
        ]
    )
    assert sorted(s.id for s in startups) == ["alpha-robotics", "beta-health"]
    assert all(s.website is None and s.domain is None for s in startups)


def test_merge_is_transitive() -> None:
    # A~B by domain, B~C by name: one entity.
    startups = resolve(
        [
            cand("Cerrado Robotics", "https://cerrado.example"),
            cand("Cerrado Robotics Ltda", "https://cerrado.example/about"),
            cand("Cerrado Robotics S.A."),
        ]
    )
    assert len(startups) == 1
    assert startups[0].id == "cerrado.example"


def test_union_of_citations_is_deduplicated() -> None:
    same = {"quote": "the same quote twice", "url": "https://news.example/x"}
    startups = resolve(
        [cand("Acme", **same), cand("Acme", **same), cand("Acme", quote="other one")]
    )
    # deduplicated and sorted by (url, quote)
    assert [c.quote for c in startups[0].citations] == ["other one", "the same quote twice"]


def test_picks_longest_description_and_most_common_country() -> None:
    startups = resolve(
        [
            cand("Acme", description="Short.", country="Brazil"),
            cand("Acme", description="A much longer description.", country="Brazil"),
            cand("Acme", description="Mid length text", country="Chile"),
        ]
    )
    assert startups[0].description == "A much longer description."
    assert startups[0].country == "Brazil"


def test_output_is_independent_of_input_order() -> None:
    candidates = [
        cand("Gamma AI", "https://gamma.example"),
        cand("Alpha", "https://alpha.example"),
        cand("Beta Vision", quote="beta quote number one"),
        cand("Beta Vision Ltda", quote="beta quote number two"),
    ]
    results = {
        tuple((s.id, s.name, len(s.citations)) for s in resolve(list(order)))
        for order in itertools.permutations(candidates)
    }
    assert len(results) == 1
    assert results.pop() == (
        ("alpha.example", "Alpha", 1),
        ("beta-vision", "Beta Vision", 2),
        ("gamma.example", "Gamma AI", 1),
    )


def test_empty_input() -> None:
    assert resolve([]) == []
