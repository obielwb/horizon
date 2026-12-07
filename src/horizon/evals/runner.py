"""Load run artifacts, evaluate them, and render/write the comparison report."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC
from pathlib import Path

from horizon.domain.models import RunResult
from horizon.evals.dataset import load_dataset
from horizon.evals.metrics import EvalReport, GateMetrics, QuoteChecker, Ratio, RunEval, evaluate

DEFAULT_RESULTS_DIR = Path("evals/results")


def load_run_result(path: Path | str) -> RunResult:
    """Load a ``RunResult`` from ``runs/<id>/result.json`` or from the run directory."""
    p = Path(path)
    if p.is_dir():
        p = p / "result.json"
    return RunResult.model_validate_json(p.read_text(encoding="utf-8"))


def run_eval(
    dataset_path: Path | str,
    result_paths: Sequence[Path | str],
    *,
    quote_checker: QuoteChecker | None = None,
) -> EvalReport:
    """Load the dataset and the given runs, and evaluate them."""
    dataset = load_dataset(dataset_path)
    results = [load_run_result(p) for p in result_paths]
    return evaluate(results, dataset, quote_checker=quote_checker, dataset_path=str(dataset_path))


def write_report(
    report: EvalReport, out_dir: Path | str = DEFAULT_RESULTS_DIR, stem: str | None = None
) -> tuple[Path, Path]:
    """Write ``<stem>.md`` and ``<stem>.json`` to ``out_dir``; return both paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = stem or f"eval-{report.generated_at.astimezone(UTC):%Y%m%d-%H%M%S}"
    md_path, json_path = out / f"{stem}.md", out / f"{stem}.json"
    md_path.write_text(render_markdown(report), encoding="utf-8")
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return md_path, json_path


# --------------------------------------------------------------------------- rendering


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _ratio(r: Ratio) -> str:
    return f"{_pct(r.value)} ({r.numerator}/{r.denominator})"


def _usd(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def _secs(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}s"


def _tiers(dist: dict[str, int]) -> str:
    return ", ".join(f"{k.replace('tier_', 'T')}: {v}" for k, v in dist.items()) or "none"


def _gate(g: GateMetrics) -> tuple[str, str, str]:
    return _pct(g.precision), _pct(g.recall), _pct(g.f1)


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(_cell(c) for c in cells) + " |"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], align: str = "") -> list[str]:
    """``align`` has one char per column: ``l`` or ``r``. Default: first left, rest right."""
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    return [_row(header), _row(sep), *(_row(r) for r in rows)]


def _run_details(run: RunEval) -> list[str]:
    lines = [f"### `{run.run_id}` ({run.model}, {run.country})", ""]
    lines.append(f"- Missed golden positives: {', '.join(run.missed_positives) or 'none'}")
    lines.append(
        f"- Gate false positives (non-AI accepted): {', '.join(run.gate_false_positives) or 'none'}"
    )
    lines.append(
        f"- Gate false negatives (AI rejected): {', '.join(run.gate_false_negatives) or 'none'}"
    )
    lines.append(f"- Scored startups not in the golden set: {len(run.unknown_entities)}")
    audit = run.citations
    lines.append(
        f"- Citations: {audit.valid}/{audit.checked} valid, {audit.source_missing} with no "
        f"stored source, {audit.claimed_verified_but_failed} marked verified by the crew "
        "but failing this audit"
    )
    if audit.failures:
        lines += ["", "Failed citations (first entries):", ""]
        rows = [
            [f.startup, f.reason, f.url, f.quote[:120] + ("…" if len(f.quote) > 120 else "")]
            for f in audit.failures
        ]
        lines += _table(["Cited for", "Reason", "URL", "Quote"], rows, align="llll")
    lines.append("")
    return lines


DEFINITIONS = """\
## Metric definitions

- **Discovery recall**: golden AI startups for the run's country that appear anywhere in
  the run (scored or rejected), divided by all golden AI startups for that country. It
  measures search and extraction coverage, independent of the relevance gate. Matching is
  by registered domain first, then by fuzzy name (normalized, rapidfuzz ratio ≥ 90; names
  shorter than 5 characters must match exactly).
- **Gate precision / recall / F1**: computed only on golden items the crew saw.
  Accepted means "in the scored list"; rejected means "in the rejected list". Positive
  class is "is an AI startup". Precision = TP / (TP + FP), recall = TP / (TP + FN).
- **Citation validity**: every distinct (URL, quote) pair in the report (startup
  citations, relevance evidence, profile citations, funding and leader citations, and
  the market findings) is re-checked against the source text stored in `result.json`
  with the same fuzzy quote matcher the guardrails use. A citation whose URL has no
  stored source counts as invalid. This is an independent audit of the `verified` flag
  set by the crew's guardrails.
- **Unknown-entity rate**: share of scored startups that do not match any golden item.
  This is not an error rate: the golden set is small and the crew is meant to find
  companies outside it. A high value means "needs a human spot-check", not "wrong".
- **Cost**: total LLM cost recorded in the run manifest, and that cost divided by the
  number of scored startups. Search API costs are not included.
- **Latency**: wall-clock time from the manifest (`finished_at - started_at`), or the
  sum of the recorded agent task times if the run did not finish.
- **Pooling**: per-model and overall numbers are micro-averages (numerators and
  denominators summed across runs). Latency is a mean over runs.
"""

CAVEATS = """\
## Caveats

- The golden set is small (tens of companies), so a single miss moves recall by several
  points. Treat differences of a few points between models as noise.
- Labels were drafted with an LLM's help and are verified by hand by the author, one at a
  time, against each company's own website. Unverified labels are flagged above.
- "Is an AI startup" is a judgment call for companies where AI is a feature rather than
  the product. Such borderline cases are noted in the dataset.
- Recall depends on what the search provider returns on that day and on the agents'
  choices; live runs are not perfectly reproducible.
- Citation validity checks that the quote exists in the retrieved text. It does not check
  that the quote supports the claim it is attached to; that still needs a human reader.
- Companies the crew dropped for reasons other than relevance (for example the
  `max_startups` cap) count as rejected when they appear in the rejected list.
"""


def render_markdown(report: EvalReport) -> str:
    """Render a human-readable comparison: one row per model, then per-run details."""
    lines = ["# Horizon evaluation report", ""]
    dataset = f"`{report.dataset_path}`" if report.dataset_path else "the golden set"
    lines.append(
        f"Generated {report.generated_at.astimezone(UTC):%Y-%m-%d %H:%M} UTC from "
        f"{len(report.runs)} run(s) against {dataset} ({report.dataset_size} labelled "
        f"companies, {report.dataset_verified} verified by hand)."
    )
    lines.append("")
    unverified = report.dataset_size - report.dataset_verified
    if unverified:
        lines += [
            f"> **Draft labels:** {unverified} of {report.dataset_size} golden labels have not "
            "been verified by a human yet. Treat these numbers as provisional.",
            "",
        ]

    header = [
        "Model",
        "Runs",
        "Scored",
        "Discovery recall",
        "Gate P",
        "Gate R",
        "Gate F1",
        "Citation validity",
        "Unknown-entity rate",
        "Cost",
        "Cost / scored",
        "Mean latency",
    ]
    groups = [*report.by_model, report.aggregate] if len(report.by_model) > 1 else report.by_model
    rows = [
        [
            f"`{g.model}`" if g.model != "all" else "**all**",
            str(g.runs),
            str(g.scored),
            _ratio(g.discovery_recall),
            *_gate(g.gate),
            _ratio(g.citation_validity),
            _ratio(g.unknown_entity_rate),
            _usd(g.total_cost_usd),
            _usd(g.cost_per_scored_startup),
            _secs(g.mean_latency_s),
        ]
        for g in groups
    ]
    lines += ["## Comparison by model", "", *_table(header, rows), ""]

    lines += ["## Tier distribution", ""]
    lines += _table(
        ["Model", "Tiers"],
        [[f"`{g.model}`", _tiers(g.tier_distribution)] for g in report.by_model],
        align="ll",
    )
    lines.append("")

    run_header = [
        "Run",
        "Model",
        "Country",
        "Status",
        "Scored",
        "Rejected",
        "Recall",
        "Gate F1",
        "Citations",
        "Cost",
        "Latency",
    ]
    run_rows = [
        [
            f"`{r.run_id}`",
            f"`{r.model}`",
            r.country,
            r.status,
            str(r.scored),
            str(r.rejected),
            _ratio(r.discovery_recall),
            _pct(r.gate.f1),
            _pct(r.citations.validity),
            _usd(r.total_cost_usd),
            _secs(r.latency_s),
        ]
        for r in report.runs
    ]
    lines += ["## Runs", "", *_table(run_header, run_rows, align="llllrrrrrrr"), ""]

    lines += ["## Details", ""]
    for run in report.runs:
        lines += _run_details(run)

    lines += [DEFINITIONS, CAVEATS]
    return "\n".join(lines).rstrip() + "\n"
