# Evaluating Horizon

Horizon's output is a list of companies with claims, citations and scores. "It looks
right" is not a measurement, so every run can be scored against a small hand-labelled
golden set. The evaluation reads only the artifacts a run already writes
(`runs/<run_id>/result.json`), so it costs nothing and can re-score any past run.

Code: [`src/horizon/evals/`](../src/horizon/evals/). Tests:
[`tests/unit/test_evals.py`](../tests/unit/test_evals.py).

## What is measured

| Metric | Question it answers | Computed on |
| --- | --- | --- |
| Discovery recall | Did search and extraction find the AI startups we know exist? | Golden AI startups for the run's country, found in scored ∪ rejected |
| Gate precision / recall / F1 | When the crew sees a known company, does the relevance gate classify it correctly? | Golden items that appear in the run (accepted = scored, rejected = rejected) |
| Citation validity | Is every quote in the report really present in the page it cites? | Every distinct (URL, quote) attached to a scored startup or a market finding |
| Unknown-entity rate | How much of the output is outside the golden set and needs a human look? | Scored startups |
| Cost and latency | What does a run cost, per scored startup, and how long does it take? | Run manifest |
| Tier distribution | Is the scoring spreading companies out, or putting everyone in one tier? | Scored startups |

Details that matter:

- **Matching** a company from a run to a golden item uses the registered domain first
  (`www.` and subdomains are ignored), then a fuzzy name match (accent- and case-folded,
  legal suffixes such as "Ltda" or "S.A.P.I. de C.V." removed, rapidfuzz ratio ≥ 90).
  Names shorter than 5 characters must match exactly, so "Nu" never matches "Nuo".
- **Discovery recall is separate from the gate.** A company the gate wrongly rejected
  still counts as discovered. This separates "search didn't find it" from "the
  classifier threw it away", which need different fixes.
- **Citation validity is an independent audit.** The crew's task guardrails already drop
  claims whose quotes they cannot find. The eval re-checks every surviving citation,
  including those of the market findings, against the source text stored in
  `result.json`, with the same matcher (`horizon.guardrails.grounding.quote_in_text`).
  It also counts citations marked `verified` by the guardrails that fail the audit; that
  number should always be zero, and anything else is a bug.
- **Unknown entities are not errors.** Finding companies outside the golden set is the
  point of the tool. The rate tells you how much of a report still needs a human
  spot-check.
- **Pooling.** Per-model and overall numbers are micro-averages: numerators and
  denominators are summed across runs, then divided.

## The golden set

[`datasets/golden.jsonl`](datasets/golden.jsonl), one company per line:

```json
{"name": "Tractian", "domain": "tractian.com", "country": "Brazil", "is_ai_startup": true,
 "gpu_relevance": "medium", "aliases": ["TRACTIAN"], "notes": "...", "verified": false}
```

| Field | Meaning |
| --- | --- |
| `name`, `aliases` | Display name and other names it is reported under |
| `domain` | Primary registered domain, the main matching key |
| `country` | Country the company is labelled under (matched against the run's country) |
| `is_ai_startup` | `true` if AI/ML is the core of the product, not a feature of it |
| `gpu_relevance` | `high` / `medium` / `low` / `none`: how GPU-heavy its AI workload plausibly is |
| `notes` | Why the label was chosen, and anything borderline |
| `verified` | `true` only after a human checked the label by hand |

It contains well-known AI startups (positives) and well-known companies that must
**not** be reported as AI startups (negatives): fintechs, marketplaces, and VC firms.
Several negatives are deliberately hard: companies like Nubank or iFood use a lot of
machine learning internally, but AI is not their product.

### Current status: draft

Every item is currently `"verified": false`. The list was drafted from public knowledge
and has not been checked line by line yet. Brazil is better covered than Mexico: the
Mexican positives are intentionally few, because a wrong label is worse than a missing
one. Expand Mexico with companies you have verified before you read anything into the
Mexico recall numbers.

### How to verify a label

For each line:

1. Open the company's website at `domain`. Confirm it is the company's own primary
   site (not a reseller, a parked domain, or a regional subsidiary) and that the company
   is still operating.
2. Confirm the country: where it was founded and where it operates. If it has moved its
   headquarters abroad, decide whether it is still in scope and say so in `notes`.
3. Decide `is_ai_startup` from the product page, not from press coverage: is AI/ML what
   the customer buys? If AI is only a feature, label it `false` or remove the item, and
   explain the call in `notes`.
4. Set `gpu_relevance` from what the product does: training or serving large models,
   computer vision or video, speech → `high`/`medium`; tabular ML → `low`.
5. Add the names it appears under in the press to `aliases`.
6. Set `"verified": true` and commit the change on its own, so the history shows who
   verified what and when.

Do not add companies you cannot verify. Small and correct beats large and noisy.

## Running an evaluation

The eval needs real runs. A model comparison is two live runs on the same country,
then one `horizon eval` over both:

```bash
# 1. Live runs (needs TAVILY_API_KEY and OPENAI_API_KEY in .env)
uv run horizon run -c Brazil --model gpt-4.1-mini --max-usd 2
uv run horizon run -c Brazil --model gpt-4.1 --max-usd 2

# 2. Find the run ids
uv run horizon runs

# 3. Score both runs; the table groups them by model
uv run horizon eval --dataset evals/datasets/golden.jsonl \
  runs/<run_id_a>/result.json runs/<run_id_b>/result.json \
  --out evals/results/2026-12-brazil-gpt-4.1-mini-vs-gpt-4.1.md
```

`make eval RUNS="runs/<a>/result.json runs/<b>/result.json"` does step 3 with the default
dataset. From Python, `horizon.evals.run_eval(...)` plus `write_report(report)` writes both
a Markdown table and the full JSON report to `evals/results/`.

For a fair comparison, run both models back to back with the same config. Search
results and fetched pages are cached on disk by query and URL, so the second crew reuses
whatever the first already retrieved for identical queries; queries the second model's
agents phrase differently go to the live API. Search results drift over days, so runs
far apart in time are not directly comparable. The agents' LLM calls are not cached, so
even a rerun with the same model can take a different path; compare several runs per
model when the differences are small.

## Where results go

Commit the Markdown (and, if you used `write_report`, the JSON) for each comparison you
want to cite to [`evals/results/`](results/). The README's evaluation table is copied from
there. Name files `YYYY-MM-<country>-<model-a>-vs-<model-b>.md`, so the history reads as
a log.

## Caveats

- The golden set is small. One miss moves recall by several points, so differences of a
  few points between models are noise.
- Labels are drafted with LLM help and verified by the author alone. There is no
  second annotator, so there is no inter-annotator agreement number.
- "AI startup" is a judgment call for companies where AI is a feature. Borderline
  cases are marked in `notes`.
- Citation validity proves a quote exists in the cited page. It does not prove the
  quote supports the claim it is attached to. That still needs a human reading a sample
  of citations (the README's curated example was spot-checked this way).
- Cost covers LLM calls only, as recorded in the run manifest. Search API usage is
  billed separately.
