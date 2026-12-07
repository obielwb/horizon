"""Evaluation metrics: compare crew runs against the golden dataset.

All metrics are computed from artifacts a run already writes (``result.json``),
so any past run can be re-scored without calling an LLM or the network.

Pooled numbers (per model and overall) are micro-averages: numerators and
denominators are summed across runs before dividing, so a run with more
golden items weighs more than a run with fewer.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime
from typing import Literal

from pydantic import Field
from rapidfuzz import fuzz

from horizon.domain.models import Citation, Model, RunResult, ScoredStartup, Startup
from horizon.evals.dataset import GoldenItem, fold_text, normalize_country, normalize_domain

QuoteChecker = Callable[[str, str], bool]
"""``(quote, source_text) -> bool``: does the quote appear in the text?"""

NAME_MATCH_THRESHOLD = 90.0
MAX_LISTED_FAILURES = 25
MARKET_SUBJECT = "Market context"
"""Subject shown for failed citations of the market findings (not tied to a startup)."""

_LEGAL_SUFFIXES = {
    "inc",
    "llc",
    "ltd",
    "ltda",
    "sa",
    "sas",
    "sapi",
    "de",
    "cv",
    "me",
    "eireli",
    "corp",
    "company",
    "co",
}


# --------------------------------------------------------------------------- result models


class Ratio(Model):
    numerator: int
    denominator: int
    value: float | None = None


def ratio(numerator: int, denominator: int) -> Ratio:
    value = numerator / denominator if denominator else None
    return Ratio(numerator=numerator, denominator=denominator, value=value)


class GateMetrics(Model):
    """Confusion matrix of the relevance gate on golden items the crew saw.

    Positive class = "is an AI startup". Accepted = in the scored list.
    """

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None


def gate_metrics(tp: int, fp: int, fn: int, tn: int) -> GateMetrics:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1: float | None = None
    if precision is not None and recall is not None:
        total = precision + recall
        f1 = 2 * precision * recall / total if total else 0.0
    return GateMetrics(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall, f1=f1)


class CitationFailure(Model):
    startup: str = Field(description=f"Startup name, or {MARKET_SUBJECT!r} for market findings.")
    url: str
    quote: str
    reason: Literal["quote_not_found", "source_missing"]


class CitationAudit(Model):
    """Independent re-check of every citation in the report: scored startups and market."""

    checked: int = 0
    valid: int = 0
    source_missing: int = 0
    claimed_verified_but_failed: int = 0
    validity: float | None = None
    failures: list[CitationFailure] = Field(default_factory=list)


class RunEval(Model):
    run_id: str
    model: str
    country: str
    status: str
    scored: int
    rejected: int
    golden_positives: int
    golden_negatives: int
    discovery_recall: Ratio
    missed_positives: list[str]
    gate: GateMetrics
    gate_false_positives: list[str]
    gate_false_negatives: list[str]
    citations: CitationAudit
    unknown_entity_rate: Ratio
    unknown_entities: list[str]
    total_cost_usd: float
    cost_per_scored_startup: float | None
    latency_s: float
    tier_distribution: dict[str, int]


class GroupEval(Model):
    """Pooled metrics for a group of runs (one model, or everything)."""

    model: str
    runs: int
    run_ids: list[str]
    countries: list[str]
    scored: int
    discovery_recall: Ratio
    gate: GateMetrics
    citation_validity: Ratio
    unknown_entity_rate: Ratio
    total_cost_usd: float
    cost_per_scored_startup: float | None
    mean_latency_s: float | None
    tier_distribution: dict[str, int]


class EvalReport(Model):
    generated_at: datetime
    dataset_path: str | None = None
    dataset_size: int
    dataset_verified: int
    runs: list[RunEval]
    by_model: list[GroupEval]
    aggregate: GroupEval


# --------------------------------------------------------------------------- matching


def _normalize_name(name: str) -> str:
    folded = "".join(c if c.isalnum() else " " for c in fold_text(name))
    tokens = [t for t in folded.split() if t not in _LEGAL_SUFFIXES]
    return " ".join(tokens)


def _domain_matches(candidate: str, golden: str) -> bool:
    return candidate == golden or candidate.endswith("." + golden)


def _names_match(a: str, b: str, threshold: float) -> bool:
    na, nb = _normalize_name(a), _normalize_name(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if min(len(na), len(nb)) < 5:  # short names: fuzzy matching is too permissive
        return False
    return fuzz.ratio(na, nb) >= threshold


class GoldenMatcher:
    """Maps a resolved :class:`Startup` to a golden item by domain, then fuzzy name."""

    def __init__(
        self, items: Sequence[GoldenItem], name_threshold: float = NAME_MATCH_THRESHOLD
    ) -> None:
        self.items = list(items)
        self.name_threshold = name_threshold

    def match(self, startup: Startup) -> GoldenItem | None:
        domains = [
            d
            for d in (normalize_domain(startup.domain), normalize_domain(startup.website))
            if d is not None
        ]
        for item in self.items:
            if any(_domain_matches(d, item.domain) for d in domains):
                return item
        names = [startup.name, *startup.aliases]
        for item in self.items:
            if any(_names_match(n, g, self.name_threshold) for n in names for g in item.names):
                return item
        return None


# --------------------------------------------------------------------------- citations


def _url_key(url: str) -> str:
    return url.split("#", 1)[0].rstrip("/")


def iter_citations(scored: ScoredStartup) -> Iterator[Citation]:
    """Every citation a report could show for this startup."""
    yield from scored.startup.citations
    yield from scored.verdict.evidence
    yield from scored.profile.citations
    for round_ in scored.profile.funding_rounds:
        yield round_.citation
    for leader in scored.profile.leaders:
        yield leader.citation


def iter_report_citations(result: RunResult) -> Iterator[tuple[str, Citation]]:
    """``(subject, citation)`` for every citation the report shows, market findings included."""
    for scored in result.startups:
        for citation in iter_citations(scored):
            yield scored.startup.name, citation
    if result.market is not None:
        for finding in result.market.findings:
            yield MARKET_SUBJECT, finding.citation


def default_quote_checker() -> QuoteChecker:
    """The guardrails' own grounding check, imported lazily to keep evals decoupled."""
    from horizon.guardrails.grounding import quote_in_text

    return lambda quote, text: quote_in_text(quote, text)


def audit_citations(result: RunResult, checker: QuoteChecker) -> CitationAudit:
    texts: dict[str, list[str]] = {}
    for source in result.sources:
        texts.setdefault(_url_key(source.url), []).append(source.text)

    audit = CitationAudit()
    failures: list[CitationFailure] = []
    seen: set[tuple[str, str]] = set()
    for subject, citation in iter_report_citations(result):
        key = (_url_key(citation.url), citation.quote)
        if key in seen:
            continue
        seen.add(key)
        audit.checked += 1
        candidates = texts.get(key[0])
        reason: Literal["quote_not_found", "source_missing"]
        if not candidates:
            audit.source_missing += 1
            reason = "source_missing"
        elif any(checker(citation.quote, text) for text in candidates):
            audit.valid += 1
            continue
        else:
            reason = "quote_not_found"
        if citation.verified:
            audit.claimed_verified_but_failed += 1
        failures.append(
            CitationFailure(startup=subject, url=citation.url, quote=citation.quote, reason=reason)
        )
    audit.validity = audit.valid / audit.checked if audit.checked else None
    audit.failures = failures[:MAX_LISTED_FAILURES]
    return audit


# --------------------------------------------------------------------------- per run


def _latency_s(result: RunResult) -> float:
    m = result.manifest
    if m.finished_at is not None:
        return max((m.finished_at - m.started_at).total_seconds(), 0.0)
    return m.total_seconds


def golden_for_country(dataset: Sequence[GoldenItem], country: str) -> list[GoldenItem]:
    target = normalize_country(country)
    return [item for item in dataset if normalize_country(item.country) == target]


def evaluate_run(
    result: RunResult, dataset: Sequence[GoldenItem], checker: QuoteChecker
) -> RunEval:
    golden = golden_for_country(dataset, result.manifest.country)
    matcher = GoldenMatcher(golden)

    accepted: dict[str, GoldenItem] = {}  # golden domain -> item
    unknown: list[str] = []
    for scored in result.startups:
        item = matcher.match(scored.startup)
        if item is None:
            unknown.append(scored.startup.name)
        else:
            accepted[item.domain] = item
    rejected: dict[str, GoldenItem] = {}
    for rej in result.rejected:
        item = matcher.match(rej.startup)
        if item is not None and item.domain not in accepted:
            rejected[item.domain] = item

    positives = [g for g in golden if g.is_ai_startup]
    seen_domains = accepted.keys() | rejected.keys()
    found = [g for g in positives if g.domain in seen_domains]
    missed = [g.name for g in positives if g.domain not in seen_domains]

    tp = [g for g in accepted.values() if g.is_ai_startup]
    fp = [g for g in accepted.values() if not g.is_ai_startup]
    fn = [g for g in rejected.values() if g.is_ai_startup]
    tn = [g for g in rejected.values() if not g.is_ai_startup]

    n_scored = len(result.startups)
    cost = result.manifest.total_cost_usd
    return RunEval(
        run_id=result.manifest.run_id,
        model=result.manifest.model,
        country=result.manifest.country,
        status=result.manifest.status,
        scored=n_scored,
        rejected=len(result.rejected),
        golden_positives=len(positives),
        golden_negatives=len(golden) - len(positives),
        discovery_recall=ratio(len(found), len(positives)),
        missed_positives=sorted(missed),
        gate=gate_metrics(len(tp), len(fp), len(fn), len(tn)),
        gate_false_positives=sorted(g.name for g in fp),
        gate_false_negatives=sorted(g.name for g in fn),
        citations=audit_citations(result, checker),
        unknown_entity_rate=ratio(len(unknown), n_scored),
        unknown_entities=sorted(unknown),
        total_cost_usd=cost,
        cost_per_scored_startup=cost / n_scored if n_scored else None,
        latency_s=_latency_s(result),
        tier_distribution=dict(sorted(Counter(s.tier for s in result.startups).items())),
    )


# --------------------------------------------------------------------------- pooling


def _pool(label: str, runs: Sequence[RunEval]) -> GroupEval:
    def pooled(get: Callable[[RunEval], Ratio]) -> Ratio:
        return ratio(sum(get(r).numerator for r in runs), sum(get(r).denominator for r in runs))

    tiers: Counter[str] = Counter()
    for r in runs:
        tiers.update(r.tier_distribution)
    scored = sum(r.scored for r in runs)
    cost = sum(r.total_cost_usd for r in runs)
    return GroupEval(
        model=label,
        runs=len(runs),
        run_ids=[r.run_id for r in runs],
        countries=sorted({r.country for r in runs}),
        scored=scored,
        discovery_recall=pooled(lambda r: r.discovery_recall),
        gate=gate_metrics(
            sum(r.gate.tp for r in runs),
            sum(r.gate.fp for r in runs),
            sum(r.gate.fn for r in runs),
            sum(r.gate.tn for r in runs),
        ),
        citation_validity=ratio(
            sum(r.citations.valid for r in runs), sum(r.citations.checked for r in runs)
        ),
        unknown_entity_rate=pooled(lambda r: r.unknown_entity_rate),
        total_cost_usd=cost,
        cost_per_scored_startup=cost / scored if scored else None,
        mean_latency_s=sum(r.latency_s for r in runs) / len(runs) if runs else None,
        tier_distribution=dict(sorted(tiers.items())),
    )


def evaluate(
    results: Sequence[RunResult],
    dataset: Sequence[GoldenItem],
    *,
    quote_checker: QuoteChecker | None = None,
    dataset_path: str | None = None,
) -> EvalReport:
    """Score each run against the golden set and group the numbers by model.

    ``quote_checker`` defaults to the guardrails' ``quote_in_text``; tests can
    inject a simpler one.
    """
    checker = quote_checker or default_quote_checker()
    run_evals = [evaluate_run(r, dataset, checker) for r in results]
    models = sorted({r.model for r in run_evals})
    return EvalReport(
        generated_at=datetime.now(UTC),
        dataset_path=dataset_path,
        dataset_size=len(dataset),
        dataset_verified=sum(1 for g in dataset if g.verified),
        runs=run_evals,
        by_model=[_pool(m, [r for r in run_evals if r.model == m]) for m in models],
        aggregate=_pool("all", run_evals),
    )
