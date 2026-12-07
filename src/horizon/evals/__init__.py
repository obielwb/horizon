"""Offline evaluation of crew runs against a hand-labelled golden set.

Typical use::

    report = run_eval("evals/datasets/golden.jsonl", ["runs/<id>/result.json"])
    md_path, json_path = write_report(report)  # -> evals/results/
"""

from horizon.evals.dataset import DatasetError, GoldenItem, load_dataset
from horizon.evals.metrics import (
    CitationAudit,
    EvalReport,
    GateMetrics,
    GroupEval,
    QuoteChecker,
    Ratio,
    RunEval,
    evaluate,
)
from horizon.evals.runner import (
    DEFAULT_RESULTS_DIR,
    load_run_result,
    render_markdown,
    run_eval,
    write_report,
)

__all__ = [
    "DEFAULT_RESULTS_DIR",
    "CitationAudit",
    "DatasetError",
    "EvalReport",
    "GateMetrics",
    "GoldenItem",
    "GroupEval",
    "QuoteChecker",
    "Ratio",
    "RunEval",
    "evaluate",
    "load_dataset",
    "load_run_result",
    "render_markdown",
    "run_eval",
    "write_report",
]
