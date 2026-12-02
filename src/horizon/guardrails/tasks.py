"""CrewAI task guardrails: where code checks every agent's answer.

Each task of the crew has one guardrail here. CrewAI calls it with the task's
output before the next agent sees anything. A guardrail returns either
``(True, cleaned_model)``, and CrewAI hands that cleaned copy to the next task
in place of the agent's answer, or ``(False, feedback)``, and the agent retries
the task with the feedback (up to ``crew.guardrail_max_retries`` times).

What happens here and not in a prompt:

* every citation is checked against the text the tools actually retrieved
  (:mod:`~horizon.guardrails.grounding`); claims whose quote is not found are
  removed and counted;
* duplicate companies are merged and given the ``id`` later agents must use;
* the acceptance rule (AI company, in the target country, confident, with
  verified evidence) and the ``max_startups`` cap are applied;
* the validation agent's ratings are checked for completeness and for
  evidence URLs that really were retrieved.

The decisions are recorded in the shared :class:`~horizon.context.RunContext`,
so the runner assembles the result from facts, not from prose.

This module does not use ``from __future__ import annotations``: CrewAI
inspects a guardrail's return annotation at runtime and needs the real
``tuple[bool, Any]`` object, not its string form.
"""

from collections.abc import Iterable
from typing import Any, Protocol, TypeVar

import structlog
from crewai.tasks.task_output import TaskOutput
from pydantic import BaseModel, ValidationError

from horizon.context import RunContext
from horizon.domain.models import (
    Dimension,
    DimensionScore,
    RejectedCandidate,
    RelevanceVerdict,
    Startup,
)
from horizon.guardrails._urls import registered_domain
from horizon.guardrails.grounding import (
    ground_candidates,
    is_filled,
    keep_supported,
    keep_verified,
    normalize_text,
)
from horizon.guardrails.resolve import resolve
from horizon.outputs import (
    CompanyFunding,
    CompanyLeadership,
    DiscoveredStartup,
    DiscoveryOutput,
    FundingOutput,
    LeadershipOutput,
    MarketOutput,
    Qualification,
    QualificationOutput,
    StartupValidation,
    ValidationOutput,
)

log = structlog.get_logger(__name__)

GuardrailResult = tuple[bool, Any]
"""What CrewAI expects from a guardrail: (passed, cleaned output or feedback)."""

ModelT = TypeVar("ModelT", bound=BaseModel)

NO_VERIFIED_QUOTES = (
    "None of your {what} had a quote found in the retrieved sources. Use web_search "
    "or fetch_page, then copy each quote verbatim from a <source> block and cite "
    "that block's url."
)
NO_EVIDENCE = "No evidence in the retrieved sources."
LEADERSHIP_FACTS = ("founded_year", "headquarters", "employee_range")
"""Leadership facts with no per-field citation: they stand on ``evidence``."""


class _HasStartupId(Protocol):
    @property
    def startup_id(self) -> str: ...


IdT = TypeVar("IdT", bound=_HasStartupId)


def parse_output(output: TaskOutput, model: type[ModelT]) -> ModelT | str:
    """The task's answer as ``model``, or feedback saying why it is not one.

    CrewAI only fills ``output.pydantic`` when the answer came back as a model;
    a ReAct agent's final answer is text, so it is parsed from ``output.raw``
    (the JSON object in it, if the model wrapped it in prose).
    """
    if isinstance(output.pydantic, model):
        return output.pydantic
    raw = output.raw.strip()
    candidate = raw if raw.startswith("{") else raw[raw.find("{") : raw.rfind("}") + 1]
    try:
        return model.model_validate_json(candidate)
    except ValidationError as exc:
        error = exc.errors()[0]
        where = ".".join(str(part) for part in error["loc"]) or "answer"
        return (
            f"Your answer is not a valid {model.__name__} JSON object ({where}: {error['msg']}). "
            "Reply with the JSON object only, following the schema."
        )


def first_per_id(items: Iterable[IdT], allowed: Iterable[str]) -> dict[str, IdT]:
    """The first item for each allowed ``startup_id``, in input order.

    Unknown ids are how a model smuggles in a company nobody discovered (or
    one the relevance gate rejected), so their claims are dropped.
    """
    permitted = set(allowed)
    kept: dict[str, IdT] = {}
    for item in items:
        if item.startup_id in permitted:
            kept.setdefault(item.startup_id, item)
    return kept


def _rank(startups: Iterable[Startup]) -> list[Startup]:
    """Best-evidenced first: more verified quotes, then more independent domains."""

    def key(s: Startup) -> tuple[int, int, str]:
        domains = {registered_domain(c.url) for c in s.citations}
        return (-len(s.citations), -len(domains), s.id)

    return sorted(startups, key=key)


def _as_discovered(startup: Startup) -> DiscoveredStartup:
    return DiscoveredStartup(
        id=startup.id,
        name=startup.name,
        aliases=startup.aliases,
        website=startup.website,
        country=startup.country,
        description=startup.description,
        evidence=startup.citations,
    )


def _verdict(q: Qualification) -> RelevanceVerdict:
    return RelevanceVerdict(
        is_ai_company=q.is_ai_company,
        in_target_country=q.in_target_country,
        confidence=q.confidence,
        rationale=q.rationale,
        evidence=q.evidence,
    )


def _unvalidated(startup_id: str) -> StartupValidation:
    """Stand-in for an accepted startup the validation agent skipped."""
    return StartupValidation(
        startup_id=startup_id,
        scores=[DimensionScore(dimension=d, score=1, rationale=NO_EVIDENCE) for d in Dimension],
        red_flags=["The validation agent returned no assessment; scored as no evidence."],
        summary="Not assessed by the validation agent.",
    )


class TaskGuardrails:
    """One guardrail per crew task, all sharing the run's :class:`RunContext`.

    Guardrails may run several times for one task (once per retry), so each
    call recomputes its decisions instead of appending to earlier ones.
    """

    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx

    # ----------------------------------------------------------------------- 1. discovery

    def discovery(self, output: TaskOutput) -> GuardrailResult:
        """Ground the candidates, merge duplicates, assign ids, keep the best evidenced."""
        parsed = parse_output(output, DiscoveryOutput)
        if isinstance(parsed, str):
            return False, parsed
        if not parsed.startups:
            return False, (
                "You listed no startups. Run web_search (start with the suggested searches) "
                "and list every AI company the results name, each with a verbatim quote."
            )
        grounded = ground_candidates(parsed.startups, self.ctx.sources)
        claimed = sum(len(c.evidence) for c in parsed.startups)
        self._dropped("discovery_task", claimed - sum(len(c.evidence) for c in grounded))
        if not grounded:
            return False, NO_VERIFIED_QUOTES.format(what="candidates")
        ranked = _rank(resolve(grounded))[: self.ctx.config.max_startups * 2]
        self.ctx.startups = {s.id: s for s in ranked}
        log.info("guardrail.discovery", proposed=len(parsed.startups), kept=len(ranked))
        return True, DiscoveryOutput(startups=[_as_discovered(s) for s in ranked])

    # ----------------------------------------------------------------------- 2. qualification

    def qualification(self, output: TaskOutput) -> GuardrailResult:
        """Ground each verdict, apply the acceptance rule, pass on only accepted startups."""
        parsed = parse_output(output, QualificationOutput)
        if isinstance(parsed, str):
            return False, parsed
        known = first_per_id(parsed.qualifications, self.ctx.startups)
        if not known:
            return False, (
                "None of your qualifications used a startup id from the discovery output. "
                f"Assess each of these ids: {', '.join(self.ctx.startups)}."
            )
        grounded: dict[str, Qualification] = {}
        dropped = 0
        for startup_id, q in known.items():
            evidence, n = keep_verified(q.evidence, self.ctx.sources)
            grounded[startup_id] = q.model_copy(update={"evidence": evidence})
            dropped += n
        self._dropped("qualification_task", dropped)
        if not any(q.evidence for q in grounded.values()):
            return False, NO_VERIFIED_QUOTES.format(what="qualifications")
        self._decide(grounded)
        log.info(
            "guardrail.qualification",
            accepted=len(self.ctx.accepted),
            rejected=len(self.ctx.rejected),
        )
        accepted = [self._identified(grounded[startup_id]) for startup_id in self.ctx.accepted]
        return True, QualificationOutput(qualifications=accepted)

    def _identified(self, q: Qualification) -> Qualification:
        """``q`` with the company's name and website, for the agents that research it next."""
        startup = self.ctx.startups[q.startup_id]
        return q.model_copy(update={"name": startup.name, "website": startup.website})

    def _decide(self, quals: dict[str, Qualification]) -> None:
        """Record verdicts, accepted ids and rejections (with reasons) in the context.

        The most confident qualifications are considered first, so when more
        startups pass than ``max_startups`` allows, the cap cuts the weakest.
        """
        cap = self.ctx.config.max_startups
        accepted: list[str] = []
        rejected: list[RejectedCandidate] = []
        order = sorted(
            quals.values(), key=lambda q: (-q.confidence, -len(q.evidence), q.startup_id)
        )
        for q in order:
            reason = self._rejection_reason(q)
            if reason is None and len(accepted) >= cap:
                reason = f"over the cap of {cap} startups per run"
            if reason is None:
                accepted.append(q.startup_id)
            else:
                rejected.append(
                    RejectedCandidate(startup=self.ctx.startups[q.startup_id], reason=reason)
                )
        rejected += [
            RejectedCandidate(startup=s, reason="not assessed by the qualification agent")
            for startup_id, s in self.ctx.startups.items()
            if startup_id not in quals
        ]
        for startup_id in accepted:
            if quals[startup_id].in_target_country:
                startup = self.ctx.startups[startup_id]
                self.ctx.startups[startup_id] = startup.model_copy(
                    update={"country": self.ctx.country}
                )
        self.ctx.verdicts = {startup_id: _verdict(q) for startup_id, q in quals.items()}
        self.ctx.accepted = accepted
        self.ctx.rejected = rejected

    def _rejection_reason(self, q: Qualification) -> str | None:
        """The acceptance rule, in code: ``None`` means accepted."""
        minimum = self.ctx.config.scoring.min_relevance_confidence
        if not q.evidence:
            return "no verified evidence for the verdict"
        if not q.is_ai_company:
            return f"not an AI company: {q.rationale}"
        if q.in_target_country is False:
            return f"not based in {self.ctx.country}: {q.rationale}"
        if q.confidence < minimum:
            return f"confidence {q.confidence:.2f} is below the {minimum:.2f} minimum"
        return None

    # ----------------------------------------------------------------------- 3. funding

    def funding(self, output: TaskOutput) -> GuardrailResult:
        """Keep funding rounds whose quote verifies, for accepted startups only."""
        parsed = parse_output(output, FundingOutput)
        if isinstance(parsed, str):
            return False, parsed
        known = first_per_id(parsed.companies, self.ctx.accepted)
        claimed = sum(len(c.rounds) for c in parsed.companies)
        companies = [self._ground_funding(c) for c in known.values()]
        kept = sum(len(c.rounds) for c in companies)
        self._dropped("funding_research_task", claimed - kept)
        if claimed and not kept:
            return False, NO_VERIFIED_QUOTES.format(what="funding rounds")
        return True, FundingOutput(companies=companies)

    def _ground_funding(self, company: CompanyFunding) -> CompanyFunding:
        """Drop unverified rounds, and investors no verified quote names."""
        rounds, _ = keep_supported(company.rounds, self.ctx.sources)
        quotes = [normalize_text(r.citation.quote) for r in rounds]
        investors = [
            name
            for name in company.notable_investors
            if any(normalize_text(name) in quote for quote in quotes)
        ]
        return company.model_copy(update={"rounds": rounds, "notable_investors": investors})

    # ----------------------------------------------------------------------- 4. leadership

    def leadership(self, output: TaskOutput) -> GuardrailResult:
        """Keep leaders whose quote verifies; company facts need verified evidence."""
        parsed = parse_output(output, LeadershipOutput)
        if isinstance(parsed, str):
            return False, parsed
        known = first_per_id(parsed.companies, self.ctx.accepted)
        claimed = sum(len(c.leaders) + len(c.evidence) for c in parsed.companies)
        companies = [self._ground_leadership(c) for c in known.values()]
        kept = sum(len(c.leaders) + len(c.evidence) for c in companies)
        cleared = sum(
            is_filled(getattr(before, name)) and not is_filled(getattr(after, name))
            for before, after in zip(known.values(), companies, strict=True)
            for name in LEADERSHIP_FACTS
        )
        self._dropped("leadership_research_task", claimed - kept + cleared)
        if claimed and not kept:
            return False, NO_VERIFIED_QUOTES.format(what="leaders or company facts")
        return True, LeadershipOutput(companies=companies)

    def _ground_leadership(self, company: CompanyLeadership) -> CompanyLeadership:
        leaders, _ = keep_supported(company.leaders, self.ctx.sources)
        evidence, _ = keep_verified(company.evidence, self.ctx.sources)
        update: dict[str, object] = {"leaders": leaders, "evidence": evidence}
        if not evidence:
            update |= dict.fromkeys(LEADERSHIP_FACTS)
        return company.model_copy(update=update)

    # ----------------------------------------------------------------------- 5. market

    def market(self, output: TaskOutput) -> GuardrailResult:
        """Keep the market findings whose quote verifies."""
        parsed = parse_output(output, MarketOutput)
        if isinstance(parsed, str):
            return False, parsed
        if not parsed.findings:
            return False, (
                "Your market report has no findings. Search for the AI ecosystem, investment "
                "climate and policy, and support each finding with a verbatim quote."
            )
        findings, dropped = keep_supported(parsed.findings, self.ctx.sources)
        self._dropped("market_analysis_task", dropped)
        if not findings:
            return False, NO_VERIFIED_QUOTES.format(what="market findings")
        return True, parsed.model_copy(update={"findings": findings})

    # ----------------------------------------------------------------------- 6. validation

    def validation(self, output: TaskOutput) -> GuardrailResult:
        """Complete and check the ratings of every accepted startup."""
        parsed = parse_output(output, ValidationOutput)
        if isinstance(parsed, str):
            return False, parsed
        known = first_per_id(parsed.validations, self.ctx.accepted)
        if self.ctx.accepted and not known:
            return False, (
                "Return one validation per accepted startup, using these ids: "
                f"{', '.join(self.ctx.accepted)}."
            )
        validations: list[StartupValidation] = []
        capped = 0
        for startup_id in self.ctx.accepted:
            validation = known.get(startup_id)
            if validation is None:
                validations.append(_unvalidated(startup_id))
                continue
            scores, n = self._check_scores(validation.scores)
            validations.append(validation.model_copy(update={"scores": scores}))
            capped += n
        self._dropped("validation_and_scoring_task", capped)
        return True, ValidationOutput(validations=validations)

    def _check_scores(self, scores: list[DimensionScore]) -> tuple[list[DimensionScore], int]:
        """One rating per dimension, in rubric order, citing only retrieved URLs.

        A missing dimension is rated 1 ("no evidence"), as the rubric says. A
        rating above 1 left without any retrieved evidence URL is capped at 1:
        the rubric does not allow a score the sources cannot back. Returns the
        ratings and how many were capped.
        """
        first: dict[Dimension, DimensionScore] = {}
        for rated in scores:
            first.setdefault(rated.dimension, rated)
        checked: list[DimensionScore] = []
        capped = 0
        for dimension in Dimension:
            score = first.get(dimension)
            if score is None:
                checked.append(DimensionScore(dimension=dimension, score=1, rationale=NO_EVIDENCE))
                continue
            urls = [u for u in dict.fromkeys(score.evidence_urls) if self.ctx.sources.get(u)]
            update: dict[str, object] = {"evidence_urls": urls}
            if score.score > 1 and not urls:
                capped += 1
                update |= {
                    "score": 1,
                    "rationale": f"{score.rationale} (Capped at 1: no retrieved source backs it.)",
                }
            checked.append(score.model_copy(update=update))
        return checked, capped

    # ----------------------------------------------------------------------- helpers

    def _dropped(self, task: str, n: int) -> None:
        if n:
            log.info("guardrail.dropped_claims", task=task, dropped=n)
        self.ctx.stats.add(task, n)
