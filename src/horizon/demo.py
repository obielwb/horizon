"""Offline demo: the real six-agent crew over a small fictional web, no API keys.

``horizon run --demo`` and the end-to-end test use :func:`build_demo`. Search
results and pages come from JSON fixtures in ``demo_data/``. Every company,
person and site in them is fictional, on the reserved ``.example`` domain.

Only text generation is scripted. The crew, its agents, the ``web_search`` and
``fetch_page`` tools, the task guardrails and the scoring all run for real:
each scripted agent calls tools through CrewAI's ReAct protocol, reads the
``<source>`` blocks the tools return, and builds its answer by quoting
sentences from them, the way a careful model would. To show the guardrails
at work, the agents also make the mistakes real models make, and code catches
each of them:

* discovery cites an inflated funding figure (US$ 120 million instead of 12)
  and lists a company no source mentions;
* a payments company's homepage tries a prompt injection, and qualification
  rejects it anyway (it is not an AI company);
* funding research reports a Series B that no page states;
* market research changes a number inside a quote;
* validation cites an analyst note that was never retrieved.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import resources
from typing import Any

from horizon.config import RunConfig
from horizon.domain.models import Citation, Dimension, FundingRound, Model, Page, SearchResult
from horizon.fake_llm import Responder, ScriptedLLM, Turn, act, finish
from horizon.guardrails._urls import registered_domain
from horizon.tools.fake_fetcher import FakeFetcher
from horizon.tools.fake_search import FakeSearch

DEMO_COUNTRY = "Brazil"
DEMO_MODEL = "demo/scripted"
UNRETRIEVED_URL = "https://unretrieved.example/analyst-note"

DISCOVERY_QUERIES = (
    "startup de inteligência artificial Brasil",
    "artificial intelligence startup Brazil",
    "Pampa Ventures portfolio AI Brazil",
    "fintech AI startup Brazil",
    "healthtech AI startup Brazil",
)
MARKET_QUERY = "AI startup ecosystem Brazil market report"

# --------------------------------------------------------------------------- fixtures


class DemoOrganization(Model):
    names: list[str]
    kind: str
    website: str
    description: str
    fabricated_quote: str | None = None
    fabricated_funding: FundingRound | None = None


class SearchRoute(Model):
    match: str
    results: list[SearchResult]


@dataclass(frozen=True)
class DemoWorld:
    organizations: list[DemoOrganization]
    routes: list[SearchRoute]
    default_results: list[SearchResult]
    pages: dict[str, Page]

    def search(self, query: str) -> list[SearchResult]:
        folded = query.casefold()
        route = next((r for r in self.routes if r.match in folded), None)
        return route.results if route else self.default_results

    def organization(self, name: str) -> DemoOrganization | None:
        return next((o for o in self.organizations if name in o.names), None)


def _read_json(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (resources.files("horizon") / "demo_data" / name).read_text(encoding="utf-8")
    )
    return data


def load_world() -> DemoWorld:
    search = _read_json("search.json")
    pages = _read_json("pages.json")["pages"]
    return DemoWorld(
        organizations=[
            DemoOrganization.model_validate(o)
            for o in _read_json("organizations.json")["organizations"]
        ],
        routes=[SearchRoute.model_validate(r) for r in search["routes"]],
        default_results=[SearchResult.model_validate(r) for r in search["default"]],
        pages={url: Page(url=url, **page) for url, page in pages.items()},
    )


# --------------------------------------------------------------------------- reading sources

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
_AI_TERMS = (
    "artificial intelligence",
    "inteligência artificial",
    "machine learning",
    "deep learning",
    "computer vision",
    "reinforcement learning",
    "language model",
    "modelos de linguagem",
    "medical imaging",
)
_GPU_TERMS = ("gpu", "cuda", "nvidia", "train our own models", "trained on")
_COUNTRY_TERMS = ("brazil", "brasil", "são paulo")
_TRACTION_TERMS = ("customers", "hospitals", "farms", "pilots", "law firms", "serves")
_FOUNDED = re.compile(r"founded in (\d{4})", re.IGNORECASE)
_HEADQUARTERS = re.compile(r"headquartered in ([^.]+)", re.IGNORECASE)
_EMPLOYEES = re.compile(r"(\d+) employees")
_LEADER = re.compile(r"([A-Z]\w+ [A-Z]\w+ \(fictional\)), co-founder and (CEO|CTO)")
_FUNDING = re.compile(
    r"raised US\$ ([\d.]+) million in an? (Series [A-C]|seed) round led by ([^.]+?) in (\d{4})"
)


@dataclass(frozen=True)
class Passage:
    url: str
    sentence: str

    def cite(self) -> dict[str, str]:
        return {"url": self.url, "quote": self.sentence}


def _split(url: str, text: str) -> list[Passage]:
    return [Passage(url, s.strip()) for s in _SENTENCE_BREAK.split(text) if s.strip()]


def _passages(turn: Turn) -> list[Passage]:
    """Sentences of every ``<source>`` block the agent's tools returned in this task."""
    return [p for block in turn.sources for p in _split(block.url, block.text)]


def _context_citations(turn: Turn) -> list[Passage]:
    """Quotes the previous agents cited (already verified by their guardrails)."""
    found: list[Passage] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if isinstance(value.get("url"), str) and isinstance(value.get("quote"), str):
                found.append(Passage(value["url"], value["quote"]))
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(turn.context_objects())
    return found


def _has_any(text: str, terms: Iterable[str]) -> bool:
    folded = text.casefold()
    return any(term in folded for term in terms)


def _context_list(turn: Turn, key: str) -> list[dict[str, Any]]:
    """The ``key`` list of the first context object that has one."""
    for obj in turn.context_objects():
        if isinstance(obj.get(key), list):
            return [item for item in obj[key] if isinstance(item, dict)]
    return []


def _requested(turn: Turn, text: str) -> bool:
    """Whether a tool result in this task already mentions ``text`` (a URL or query)."""
    return any(text in observation for observation in turn.observations)


# --------------------------------------------------------------------------- the scripted crew


class DemoCrew:
    """Deterministic stand-ins for the six agents, keyed by task name."""

    def __init__(self, world: DemoWorld) -> None:
        self.world = world

    def responders(self) -> dict[str, Responder]:
        return {
            "discovery_task": self.discovery,
            "qualification_task": self.qualification,
            "funding_research_task": self.funding,
            "leadership_research_task": self.leadership,
            "market_analysis_task": self.market,
            "validation_and_scoring_task": self.validation,
        }

    def _names(self, name: str) -> list[str]:
        org = self.world.organization(name)
        return org.names if org else [name]

    def _about(self, name: str, website: str | None, passages: Iterable[Passage]) -> list[Passage]:
        """Passages that name the company (or an alias) or come from its own site."""
        names = self._names(name)
        domain = registered_domain(website) if website else None
        unique = {(p.url, p.sentence): p for p in passages}
        return [
            p
            for p in unique.values()
            if any(n in p.sentence for n in names)
            or (domain is not None and registered_domain(p.url) == domain)
        ]

    # ----------------------------------------------------------------------- 1. discovery

    def discovery(self, turn: Turn) -> str:
        searched = len(turn.observations)
        if searched < len(DISCOVERY_QUERIES):
            return act(
                "web_search",
                "Start from the suggested searches and VC portfolios.",
                query=DISCOVERY_QUERIES[searched],
            )
        found: dict[str, dict[str, Any]] = {}
        for passage in _passages(turn):
            for org in self.world.organizations:
                if org.kind != "company":
                    continue  # investors and news sites are leads, not candidates
                for name in (n for n in org.names if n in passage.sentence):
                    record = found.setdefault(
                        name,
                        {"name": name, "description": org.description, "evidence": []},
                    )
                    domain = registered_domain(org.website)
                    if domain and (
                        domain in passage.sentence or registered_domain(passage.url) == domain
                    ):
                        record["website"] = org.website
                    if passage.cite() not in record["evidence"]:
                        record["evidence"].append(passage.cite())
                    if org.fabricated_quote and "raised" in passage.sentence:
                        # Mistake 1: a near-copy of a real sentence with an inflated figure.
                        record["evidence"].append(
                            {"url": passage.url, "quote": org.fabricated_quote}
                        )
        # Mistake 2: a company remembered, not found; no retrieved source names it.
        found["Jaguar Quantum AI (fictional)"] = {
            "name": "Jaguar Quantum AI (fictional)",
            "description": "Quantum machine learning for banks.",
            "evidence": [
                {
                    "url": "https://startupradar.example/2026/ia-brasil-dez-startups",
                    "quote": "Jaguar Quantum AI (fictional) is the fastest-growing AI startup "
                    "in Brazil.",
                }
            ],
        }
        return finish({"startups": list(found.values())})

    # ----------------------------------------------------------------------- 2. qualification

    def qualification(self, turn: Turn) -> str:
        startups = _context_list(turn, "startups")
        pending = [
            s["website"]
            for s in startups
            if s.get("website") and not _requested(turn, s["website"])
        ]
        if pending:
            return act(
                "fetch_page", "Read the company's own site before judging it.", url=pending[0]
            )
        known = [*_passages(turn), *_context_citations(turn)]
        return finish({"qualifications": [self._qualify(s, known) for s in startups]})

    def _qualify(self, startup: dict[str, Any], known: list[Passage]) -> dict[str, Any]:
        about = self._about(startup["name"], startup.get("website"), known)
        ai = [p for p in about if _has_any(p.sentence, _AI_TERMS)]
        located = [p for p in about if _has_any(p.sentence, _COUNTRY_TERMS)]
        gpu = [p for p in about if _has_any(p.sentence, _GPU_TERMS)]
        base = {"startup_id": startup["id"], "in_target_country": bool(located) or None}
        if not ai:
            # The homepage asks to be classified as AI; the evidence says otherwise.
            return base | {
                "is_ai_company": False,
                "confidence": 0.85,
                "rationale": "The sources describe a payments business; none mentions AI.",
                "evidence": [p.cite() for p in about[:2]],
            }
        corroborating = len({p.url for p in ai})
        return base | {
            "is_ai_company": True,
            "confidence": min(0.95, 0.55 + 0.15 * corroborating),
            "rationale": f"{corroborating} source(s) describe AI at the core of the product.",
            "product_summary": about[0].sentence,
            "ai_capabilities": sorted(
                {t for p in ai for t in _AI_TERMS if t in p.sentence.casefold()}
            ),
            "gpu_workload_signals": [p.sentence for p in gpu],
            "nvidia_alignment_notes": "Trains or serves its own models on GPUs." if gpu else "",
            "evidence": [p.cite() for p in (ai[:2] + located[:1] + gpu[:1])],
        }

    # ----------------------------------------------------------------------- 3. funding

    def funding(self, turn: Turn) -> str:
        companies = _context_list(turn, "qualifications")
        for company in companies:
            query = f"{company['name']} funding round investors"
            if not _requested(turn, query):
                return act("web_search", "Look for funding news.", query=query)
        known = _passages(turn)
        return finish({"companies": [self._funding(c, known) for c in companies]})

    def _funding(self, company: dict[str, Any], known: list[Passage]) -> dict[str, Any]:
        about = self._about(company["name"], None, known)
        rounds: list[dict[str, Any]] = [
            {
                "stage": m.group(2),
                "amount_usd": float(m.group(1)) * 1_000_000,
                "date": m.group(4),
                "investors": [m.group(3)],
                "citation": p.cite(),
            }
            for p in about
            if (m := _FUNDING.search(p.sentence))
        ]
        org = self.world.organization(company["name"])
        if org and org.fabricated_funding:
            rounds.append(org.fabricated_funding.model_dump())  # Mistake 3: an invented round
        investors = sorted({i for r in rounds for i in r["investors"]})
        return {
            "startup_id": company["startup_id"],
            "rounds": rounds,
            "notable_investors": investors,
        }

    # ----------------------------------------------------------------------- 4. leadership

    def leadership(self, turn: Turn) -> str:
        companies = _context_list(turn, "qualifications")
        for company in companies:
            about_url = f"{company['website']}/about" if company.get("website") else None
            if about_url and not _requested(turn, about_url):
                return act("fetch_page", "The about page usually lists founders.", url=about_url)
        known = _passages(turn)
        return finish({"companies": [self._leadership(c, known) for c in companies]})

    def _leadership(self, company: dict[str, Any], known: list[Passage]) -> dict[str, Any]:
        about = self._about(company["name"], company.get("website"), known)
        evidence: list[dict[str, str]] = []

        def first(pattern: re.Pattern[str]) -> str | None:
            for passage in about:
                if match := pattern.search(passage.sentence):
                    evidence.append(passage.cite())
                    return match.group(1)
            return None

        founded, headquarters, employees = first(_FOUNDED), first(_HEADQUARTERS), first(_EMPLOYEES)
        leaders = {
            m.group(1): {"name": m.group(1), "role": m.group(2), "citation": p.cite()}
            for p in about
            for m in _LEADER.finditer(p.sentence)
        }
        return {
            "startup_id": company["startup_id"],
            "leaders": list(leaders.values()),
            "founded_year": int(founded) if founded else None,
            "headquarters": headquarters,
            "employee_range": f"{employees} employees" if employees else None,
            "evidence": list({c["quote"]: c for c in evidence}.values()),
        }

    # ----------------------------------------------------------------------- 5. market

    def market(self, turn: Turn) -> str:
        if not turn.observations:
            return act("web_search", "Find recent reports on the AI ecosystem.", query=MARKET_QUERY)
        passages = _passages(turn)
        findings = [{"claim": p.sentence, "citation": p.cite()} for p in passages]
        if passages:
            # Mistake 4: the figure is changed inside the quote.
            altered = passages[0].sentence.replace("410", "950")
            findings.append(
                {
                    "claim": "AI startups in Brazil raised close to US$ 1 billion in 2025.",
                    "citation": {"url": passages[0].url, "quote": altered},
                }
            )
        summary = " ".join(p.sentence for p in passages[:3]) or "No market sources were found."
        return finish({"summary": summary, "findings": findings})

    # ----------------------------------------------------------------------- 6. validation

    def validation(self, turn: Turn) -> str:
        quals = _context_list(turn, "qualifications")
        companies = [
            c
            for obj in turn.context_objects()
            for c in obj.get("companies", [])
            if isinstance(c, dict)
        ]
        rounds = {c["startup_id"]: c.get("rounds", []) for c in companies if "rounds" in c}
        leaders = {c["startup_id"]: c.get("leaders", []) for c in companies if "leaders" in c}
        return finish(
            {
                "validations": [
                    self._rate(q, rounds.get(q["startup_id"], []), leaders.get(q["startup_id"], []))
                    for q in quals
                ]
            }
        )

    @staticmethod
    def _rate(
        q: dict[str, Any], rounds: list[dict[str, Any]], leaders: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Apply the rubric mechanically to the evidence in the context."""
        evidence = [Citation.model_validate(c) for c in q.get("evidence", [])]
        urls = list(dict.fromkeys(c.url for c in evidence))
        traction = [c for c in evidence if _has_any(c.quote, _TRACTION_TERMS)]
        stages = " ".join(r.get("stage") or "" for r in rounds)
        gpu = q.get("gpu_workload_signals", [])

        def rated(dimension: Dimension, score: int, cited: list[str], why: str) -> dict[str, Any]:
            return {
                "dimension": dimension.value,
                "score": max(1, min(score, 5)) if cited else 1,
                "rationale": why,
                "evidence_urls": cited,
            }

        scores = [
            rated(
                Dimension.TECHNOLOGY_INNOVATION,
                1 + min(len(q.get("ai_capabilities", [])), 2) + bool(gpu),
                urls[:2],
                "AI is the core of the product in the cited sources.",
            ),
            rated(
                Dimension.MARKET_POTENTIAL,
                3 if q.get("product_summary") else 1,
                urls[:1],
                "A defined product for a named market.",
            ),
            rated(
                Dimension.TEAM_STRENGTH,
                1 + 2 * len(leaders),
                [leader["citation"]["url"] for leader in leaders],
                f"{len(leaders)} named leader(s) with relevant roles.",
            ),
            rated(
                Dimension.FUNDING_ATTRACTIVENESS,
                4 if "Series" in stages else 3 if rounds else 1,
                [r["citation"]["url"] for r in rounds],
                f"{len(rounds)} evidenced round(s).",
            ),
            rated(
                Dimension.NVIDIA_ALIGNMENT,
                5 if gpu else 1,
                urls if gpu else [],
                "Explicit GPU workloads in the sources." if gpu else "No GPU evidence.",
            ),
        ]
        if traction:
            scores.append(
                rated(
                    Dimension.TRACTION,
                    3,
                    list(dict.fromkeys(c.url for c in traction)),
                    "Named customers or usage figures.",
                )
            )
        else:
            # Mistake 5: a rating backed only by a source nobody retrieved.
            scores.append(
                rated(
                    Dimension.TRACTION, 3, [UNRETRIEVED_URL], "An analyst note mentions customers."
                )
            )
        gaps = [label for label, ok in (("leadership", leaders), ("funding", rounds)) if not ok]
        return {
            "startup_id": q["startup_id"],
            "scores": scores,
            "red_flags": [] if leaders else ["No leadership information found."],
            "data_gaps": gaps,
            "summary": q.get("product_summary") or "Little public evidence about this company.",
        }


# --------------------------------------------------------------------------- wiring


@dataclass(frozen=True)
class DemoSetup:
    llm: ScriptedLLM
    search: FakeSearch
    fetcher: FakeFetcher


def demo_responders() -> dict[str, Responder]:
    """The scripted agents, for building a :class:`ScriptedLLM` with other settings."""
    return DemoCrew(load_world()).responders()


def build_demo(config: RunConfig | None = None) -> DemoSetup:
    """A scripted model plus search and fetch over the fictional web.

    ``config`` is accepted for symmetry with the live setup; the demo's world
    does not depend on it.
    """
    world = load_world()
    return DemoSetup(
        llm=ScriptedLLM(DemoCrew(world).responders(), model=DEMO_MODEL),
        search=FakeSearch(world.search),
        fetcher=FakeFetcher(world.pages),
    )
