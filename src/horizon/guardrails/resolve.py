"""Entity resolution: many candidate mentions become one startup each.

The discovery guardrail runs this on the discovery agent's candidates and
assigns each resolved company the ``id`` every later agent refers to it by.

The same company shows up under several spellings ("Lumen Saúde AI",
"LumenSaude Ltda.") and is often cited from several pages. Two mentions are the
same entity when they share a registered domain, or when their normalized names
are near-identical and no conflicting domains say otherwise. Merging is
transitive (union-find), and every choice is deterministic so reruns over the
same inputs produce the same entities.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

from rapidfuzz import fuzz

from horizon.domain.models import Candidate, Citation, Startup
from horizon.guardrails._urls import company_domain

NAME_MATCH_THRESHOLD = 92.0
"""token_sort_ratio at or above which two normalized names are one company.
High on purpose: wrongly merging two companies corrupts both profiles, while
a missed merge only produces a visible duplicate."""

# Legal-entity suffixes across LatAm and the US, matched at the end of a name.
_LEGAL_SUFFIX = re.compile(
    r"[\s,]+(?:"
    r"s\.?\s?a\.?\s?p\.?\s?i\.?(?:\s+de\s+c\.?\s?v\.?)?"  # S.A.P.I. de C.V.
    r"|s\.?\s?a\.?\s+de\s+c\.?\s?v\.?"  # S.A. de C.V.
    r"|de\s+c\.?\s?v\.?"
    r"|s\.?\s?a\.?\s?s\.?"  # SAS
    r"|s\.?\s?r\.?\s?l\.?"
    r"|s\.?\s?p\.?\s?a\.?"
    r"|s/a|s\.?\s?a\.?"
    r"|ltda|ltd|limited|inc|incorporated|llc|corp|corporation|co|eireli|gmbh"
    r")\.?$"
)
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _fold(name: str) -> str:
    decomposed = unicodedata.normalize("NFKD", name.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_name(name: str) -> str:
    """``"Lumen Saúde AI Ltda."`` -> ``"lumen saude ai"``: accents and legal suffixes removed."""
    folded = _fold(name).strip()
    while (stripped := _LEGAL_SUFFIX.sub("", folded)) != folded:
        folded = stripped
    return " ".join(_NON_ALNUM.sub(" ", folded).split())


def name_slug(name: str) -> str:
    return normalize_name(name).replace(" ", "-")


class _DisjointSet:
    def __init__(self, size: int) -> None:
        self._parent = list(range(size))

    def find(self, i: int) -> int:
        while self._parent[i] != i:
            self._parent[i] = self._parent[self._parent[i]]
            i = self._parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        self._parent[self.find(b)] = self.find(a)


def _same_name(a: str, b: str) -> bool:
    return bool(a and b) and fuzz.token_sort_ratio(a, b) >= NAME_MATCH_THRESHOLD


def _cluster(candidates: Sequence[Candidate]) -> list[list[Candidate]]:
    """Group candidates into entities (union-find over domain and name links)."""
    domains = [company_domain(c.website) for c in candidates]
    names = [normalize_name(c.name) for c in candidates]
    clusters = _DisjointSet(len(candidates))
    first_with_domain: dict[str, int] = {}
    for i, domain in enumerate(domains):
        if domain is not None:
            clusters.union(first_with_domain.setdefault(domain, i), i)
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            conflicting = None not in (domains[i], domains[j]) and domains[i] != domains[j]
            if not conflicting and _same_name(names[i], names[j]):
                clusters.union(i, j)

    groups: dict[int, list[Candidate]] = {}
    for i, candidate in enumerate(candidates):
        groups.setdefault(clusters.find(i), []).append(candidate)
    return list(groups.values())


def _most_common(values: Sequence[str]) -> str | None:
    """Most frequent value; ties go to the alphabetically first, so the
    choice does not depend on the order mentions arrived in."""
    counts = Counter(values)
    return min(counts, key=lambda v: (-counts[v], v)) if counts else None


def _union_citations(group: Sequence[Candidate]) -> list[Citation]:
    unique = {(c.url, c.quote): c for candidate in group for c in candidate.evidence}
    return [unique[key] for key in sorted(unique)]


def _merge(group: Sequence[Candidate]) -> Startup:
    names = [c.name for c in group]
    name = _most_common(names) or names[0]
    website = _most_common([c.website for c in group if c.website and company_domain(c.website)])
    domain = company_domain(website)
    return Startup(
        id=domain or name_slug(name),
        name=name,
        domain=domain,
        website=website,
        country=_most_common([c.country for c in group if c.country]),
        description=min((c.description for c in group), key=lambda d: (-len(d), d)),
        aliases=sorted(set(names) - {name}),
        citations=_union_citations(group),
    )


def resolve(candidates: Sequence[Candidate]) -> list[Startup]:
    """Merge candidate mentions into startups, sorted by id.

    Links to aggregators (LinkedIn, Crunchbase, news sites...) never count as
    a company website, so two companies profiled on the same platform are not
    merged and a social profile never becomes an entity key. The merged
    entity takes the most common name, the most common own website, the
    longest description and the union of citations. The result does not
    depend on the order of ``candidates``.
    """
    return sorted((_merge(group) for group in _cluster(candidates)), key=lambda s: s.id)
