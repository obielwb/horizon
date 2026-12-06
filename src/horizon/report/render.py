"""Render a :class:`RunResult` into Markdown, email-safe HTML, CSV and run artifacts.

Rendering is split in two steps:

1. :func:`build_view` turns the domain result into plain, presentation-ready
   view objects (ranks, numbered citations, formatted numbers). All logic lives here.
2. Jinja templates only lay those view objects out.

Everything that came from an LLM or the web is untrusted. The HTML environment
autoescapes, and the ``inline_md`` filter renders a tiny, safe subset of Markdown
(no raw HTML, no images, links only when :func:`safe_url` accepts the scheme).
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from jinja2 import Environment, PackageLoader, StrictUndefined
from markdown_it import MarkdownIt
from markupsafe import Markup

from horizon.domain.models import Citation, Dimension, MarketReport, RunResult, ScoredStartup

ALLOWED_SCHEMES = frozenset({"http", "https"})

DIMENSION_LABELS: dict[Dimension, str] = {
    Dimension.TECHNOLOGY_INNOVATION: "Technology & innovation",
    Dimension.MARKET_POTENTIAL: "Market potential",
    Dimension.TEAM_STRENGTH: "Team strength",
    Dimension.FUNDING_ATTRACTIVENESS: "Funding attractiveness",
    Dimension.NVIDIA_ALIGNMENT: "NVIDIA alignment",
    Dimension.TRACTION: "Traction",
}

TIER_LABELS: dict[str, str] = {"tier_1": "Tier 1", "tier_2": "Tier 2", "tier_3": "Tier 3"}

CSV_COLUMNS: tuple[str, ...] = (
    "rank",
    "name",
    "website",
    "country",
    "tier",
    "weighted_score",
    "confidence",
    *(d.value for d in Dimension),
    "n_citations",
)

_UNSAFE_CHARS = re.compile(r"[\x00-\x20\x7f]")
_MD_LINK = re.compile(r"\[([^\]]*)\]\(([^)]*)\)")


# --------------------------------------------------------------------------- url safety


def safe_url(url: str | None) -> str | None:
    """Return ``url`` if it is an absolute http(s) URL that is safe to link, else None.

    Rejects ``javascript:``, ``data:``, relative and scheme-less URLs, and any URL
    containing whitespace or control characters (browsers silently drop tabs and
    newlines, which is how ``java\\tscript:`` slips past naive checks).
    """
    if url is None:
        return None
    candidate = url.strip()
    if not candidate or _UNSAFE_CHARS.search(candidate):
        return None
    try:
        parts = urlsplit(candidate)
    except ValueError:
        return None
    if parts.scheme.lower() not in ALLOWED_SCHEMES or not parts.netloc:
        return None
    return candidate


# --------------------------------------------------------------------------- view model


@dataclass(frozen=True)
class CitationView:
    number: int
    url: str
    href: str | None
    quote: str
    verified: bool


@dataclass(frozen=True)
class FactView:
    label: str
    value: str
    refs: list[CitationView] = field(default_factory=list)


@dataclass(frozen=True)
class DimensionView:
    label: str
    score: int
    rationale: str
    refs: list[CitationView] = field(default_factory=list)


@dataclass(frozen=True)
class StartupView:
    rank: int
    anchor: str
    name: str
    website: str | None
    website_href: str | None
    country: str
    tier: str
    weighted_score: float
    confidence: float
    top_signals: list[str]
    description: str
    summary: str
    facts: list[FactView]
    dimensions: list[DimensionView]
    red_flags: list[str]
    citations: list[CitationView]


@dataclass(frozen=True)
class RejectedView:
    name: str
    website: str | None
    website_href: str | None
    reason: str


@dataclass(frozen=True)
class MarketFindingView:
    claim: str
    refs: list[CitationView]


@dataclass(frozen=True)
class MarketView:
    """Country-level context: a summary plus findings with their own numbered sources."""

    anchor: str
    summary: str
    findings: list[MarketFindingView]
    citations: list[CitationView]


@dataclass(frozen=True)
class ReportView:
    run_id: str
    country: str
    date: str
    model: str
    cost_usd: float
    duration_s: float
    status: str
    warning: str | None
    startups: list[StartupView]
    market: MarketView | None
    rejected: list[RejectedView]
    counts: dict[str, int]


class _CitationIndex:
    """Numbers a startup's citations [1], [2]... deduplicating by (url, quote)."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str], CitationView] = {}

    def add(self, citation: Citation) -> CitationView:
        key = (citation.url, citation.quote)
        if key not in self._items:
            self._items[key] = CitationView(
                number=len(self._items) + 1,
                url=citation.url,
                href=safe_url(citation.url),
                quote=citation.quote,
                verified=citation.verified,
            )
        return self._items[key]

    def add_all(self, citations: list[Citation]) -> list[CitationView]:
        return _unique([self.add(c) for c in citations])

    def for_url(self, url: str) -> CitationView:
        """First citation for ``url``; adds a quote-less one if none exists yet."""
        for item in self._items.values():
            if item.url == url:
                return item
        return self.add(Citation(url=url, quote="", verified=False))

    def all(self) -> list[CitationView]:
        return list(self._items.values())


def _unique(refs: list[CitationView]) -> list[CitationView]:
    seen: set[int] = set()
    out: list[CitationView] = []
    for ref in refs:
        if ref.number not in seen:
            seen.add(ref.number)
            out.append(ref)
    return out


def ranked(result: RunResult) -> list[ScoredStartup]:
    """Startups ordered by weighted score, highest first (stable for ties)."""
    return sorted(result.startups, key=lambda s: s.weighted_score, reverse=True)


def _usd(amount: float) -> str:
    if amount >= 1_000_000:
        return f"US${amount / 1_000_000:.1f}M"
    if amount >= 1_000:
        return f"US${amount / 1_000:.0f}k"
    return f"US${amount:.0f}"


def _profile_facts(item: ScoredStartup, index: _CitationIndex) -> list[FactView]:
    p = item.profile
    general = index.add_all(p.citations)
    facts: list[FactView] = []
    if p.product_summary:
        facts.append(FactView("Product", p.product_summary, general))
    if p.ai_capabilities:
        facts.append(FactView("AI capabilities", ", ".join(p.ai_capabilities)))
    if p.gpu_workload_signals:
        facts.append(FactView("GPU workload signals", ", ".join(p.gpu_workload_signals)))
    if p.founded_year:
        facts.append(FactView("Founded", str(p.founded_year)))
    if p.headquarters:
        facts.append(FactView("Headquarters", p.headquarters))
    if p.employee_range:
        facts.append(FactView("Employees", p.employee_range))
    for r in p.funding_rounds:
        bits = [r.stage or "Round", _usd(r.amount_usd) if r.amount_usd else None, r.date]
        value = ", ".join(b for b in bits if b)
        if r.investors:
            value += f" (investors: {', '.join(r.investors)})"
        facts.append(FactView("Funding", value, [index.add(r.citation)]))
    for leader in p.leaders:
        facts.append(
            FactView("Leadership", f"{leader.name}, {leader.role}", [index.add(leader.citation)])
        )
    if p.missing_fields:
        facts.append(FactView("Not found in sources", ", ".join(p.missing_fields)))
    return facts


def _dimensions(item: ScoredStartup, index: _CitationIndex) -> list[DimensionView]:
    views: list[DimensionView] = []
    for dim in Dimension:
        score = item.assessment.score_for(dim)
        if score is None:
            continue
        refs = _unique([index.for_url(u) for u in score.evidence_urls])
        views.append(DimensionView(DIMENSION_LABELS[dim], score.score, score.rationale, refs))
    return views


def _top_signals(item: ScoredStartup, limit: int = 3) -> list[str]:
    pool = [*item.profile.gpu_workload_signals, *item.profile.ai_capabilities]
    return list(dict.fromkeys(pool))[:limit]


def _startup_view(rank: int, item: ScoredStartup) -> StartupView:
    s = item.startup
    index = _CitationIndex()
    index.add_all(s.citations)
    index.add_all(item.verdict.evidence)
    facts = _profile_facts(item, index)
    dimensions = _dimensions(item, index)
    return StartupView(
        rank=rank,
        anchor=f"startup-{rank}",
        name=s.name,
        website=s.website,
        website_href=safe_url(s.website),
        country=s.country or "",
        tier=TIER_LABELS.get(item.tier, item.tier),
        weighted_score=item.weighted_score,
        confidence=item.confidence,
        top_signals=_top_signals(item),
        description=s.description,
        summary=item.assessment.summary,
        facts=facts,
        dimensions=dimensions,
        red_flags=item.assessment.red_flags,
        citations=index.all(),
    )


def _market_view(market: MarketReport) -> MarketView:
    index = _CitationIndex()
    findings = [MarketFindingView(f.claim, [index.add(f.citation)]) for f in market.findings]
    return MarketView(
        anchor="market", summary=market.summary, findings=findings, citations=index.all()
    )


def count_citations(item: ScoredStartup) -> int:
    """Number of distinct sources cited for one startup (as numbered in the report)."""
    return len(_startup_view(1, item).citations)


def run_duration_s(result: RunResult) -> float:
    """Wall-clock duration of a run (sum of recorded task times if it never finished)."""
    m = result.manifest
    if m.finished_at is not None:
        return max((m.finished_at - m.started_at).total_seconds(), 0.0)
    return m.total_seconds


def _warning(result: RunResult) -> str | None:
    m = result.manifest
    if m.status == "success":
        return None
    messages = {
        "budget_exceeded": "The run stopped early because it reached its cost budget. "
        "Results below are partial.",
        "failed": "The run failed before finishing. Results below are partial or empty.",
        "running": "The run had not finished when this report was generated.",
    }
    text = messages[m.status]
    return f"{text} Error: {m.error}" if m.error else text


def _date(value: datetime) -> str:
    if value.tzinfo is None:
        return value.strftime("%Y-%m-%d %H:%M")
    return value.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def build_view(result: RunResult) -> ReportView:
    """Presentation model shared by the Markdown and HTML templates."""
    m = result.manifest
    return ReportView(
        run_id=m.run_id,
        country=m.country,
        date=_date(m.started_at),
        model=m.model,
        cost_usd=m.total_cost_usd,
        duration_s=run_duration_s(result),
        status=m.status,
        warning=_warning(result),
        startups=[_startup_view(i, s) for i, s in enumerate(ranked(result), start=1)],
        market=_market_view(result.market) if result.market is not None else None,
        rejected=[
            RejectedView(
                name=r.startup.name,
                website=r.startup.website,
                website_href=safe_url(r.startup.website),
                reason=r.reason,
            )
            for r in result.rejected
        ],
        counts=dict(m.counts),
    )


# --------------------------------------------------------------------------- text filters


def _make_markdown() -> MarkdownIt:
    md = MarkdownIt("commonmark", {"html": False, "linkify": False})
    md.disable("image")
    md.validateLink = lambda url: safe_url(url) is not None  # type: ignore[method-assign]
    return md


_MD = _make_markdown()


def inline_md(text: str | None) -> Markup:
    """Render untrusted text as safe inline HTML.

    Raw HTML is escaped, only emphasis/code/links survive, and links with a
    non-http(s) scheme are left as plain text by ``validateLink``.
    """
    if not text:
        return Markup("")
    return Markup(_MD.renderInline(" ".join(text.split())))


def md_text(text: str | None) -> str:
    """Make untrusted text safe to embed in a Markdown document (and its tables).

    Collapses whitespace (keeps tables and lists intact), escapes ``|`` and angle
    brackets (no raw HTML in Markdown viewers) and drops links whose URL is unsafe.
    """
    if not text:
        return ""
    flat = " ".join(text.split())

    def _link(match: re.Match[str]) -> str:
        label, url = match.group(1), match.group(2)
        return match.group(0) if safe_url(url) else label

    flat = _MD_LINK.sub(_link, flat)
    return flat.replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


def _md_url(url: str | None) -> str:
    """URL as a Markdown link target: angle-bracketed so parentheses stay intact."""
    href = safe_url(url)
    if href is None:
        return ""
    return "<" + href.replace("<", "%3C").replace(">", "%3E") + ">"


def _environment(*, autoescape: bool) -> Environment:
    env = Environment(
        loader=PackageLoader("horizon.report", "templates"),
        autoescape=autoescape,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    env.filters["inline_md"] = inline_md
    env.filters["md"] = md_text
    env.filters["md_url"] = _md_url
    return env


_MD_ENV = _environment(autoescape=False)
_HTML_ENV = _environment(autoescape=True)


# --------------------------------------------------------------------------- outputs


def render_markdown(result: RunResult) -> str:
    """Full Markdown report for one run."""
    return _MD_ENV.get_template("report.md.j2").render(r=build_view(result))


def render_html(result: RunResult) -> str:
    """Email-safe HTML report: inline CSS, table layout, escaped untrusted text."""
    return _HTML_ENV.get_template("report.html.j2").render(r=build_view(result))


def to_csv(result: RunResult) -> str:
    """One row per scored startup, ranked by weighted score."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for rank, item in enumerate(ranked(result), start=1):
        dims = [item.assessment.score_for(d) for d in Dimension]
        writer.writerow(
            [
                rank,
                item.startup.name,
                item.startup.website or "",
                item.startup.country or "",
                item.tier,
                f"{item.weighted_score:.1f}",
                f"{item.confidence:.2f}",
                *(d.score if d else "" for d in dims),
                count_citations(item),
            ]
        )
    return buf.getvalue()


def write_run_artifacts(result: RunResult, out_dir: Path) -> dict[str, Path]:
    """Write every artifact of a run to ``out_dir/<run_id>/`` and return their paths.

    Keys: ``result``, ``manifest``, ``markdown``, ``html``, ``csv``.
    """
    run_dir = out_dir / result.manifest.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    contents = {
        "result": ("result.json", result.model_dump_json(indent=2)),
        "manifest": ("manifest.json", result.manifest.model_dump_json(indent=2)),
        "markdown": ("report.md", render_markdown(result)),
        "html": ("report.html", render_html(result)),
        "csv": ("startups.csv", to_csv(result)),
    }
    paths: dict[str, Path] = {}
    for key, (filename, text) in contents.items():
        path = run_dir / filename
        path.write_text(text, encoding="utf-8")
        paths[key] = path
    return paths
