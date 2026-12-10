<p align="center">
  <strong><a href="https://www.inteli.edu.br/">Inteli — Instituto de Tecnologia e Liderança</a></strong>
  · Challenge partner:
  <strong><a href="https://www.nvidia.com/en-us/startups/">NVIDIA Inception</a></strong>
</p>

# Horizon

**A CrewAI crew of six specialist agents that discovers, verifies and scores Latin American AI startups for NVIDIA Inception. Code checks every quote an agent cites against the pages the crew actually read, before the next agent sees it.**

[![CI](https://github.com/obielwb/horizon/actions/workflows/ci.yml/badge.svg)](https://github.com/obielwb/horizon/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue.svg)](https://www.python.org/downloads/)
[![CrewAI](https://img.shields.io/badge/built%20with-CrewAI-ff5a50.svg)](https://www.crewai.com/)
[![Checked with mypy](https://img.shields.io/badge/mypy-strict-2a6db2.svg)](https://mypy-lang.org/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

> **Origin:** built for the NVIDIA Inception challenge of the Inteli Academy Challenge. This is an academic project, not an official NVIDIA product.

## Why

Information about Latin American AI startups is scattered across VC portfolios,
accelerator lists, local press and company websites, in Portuguese, Spanish and English.
Finding the companies that fit NVIDIA Inception (a real AI product, GPU-relevant
workloads, credible traction) is manual work that has to be redone country by country,
and the result is a spreadsheet nobody can audit.

Horizon splits that research the way an analyst team would, across six specialist
agents, and keeps it auditable. Give it a country (and optionally VC firms to focus on)
and it returns a ranked, tiered list. Each company has a profile, a rubric assessment
and footnoted citations you can check in seconds, plus a cited brief on the country's
AI market.

## How it works

The six agents run in sequence (CrewAI `Process.sequential`); their roles and tasks live
in [`agents.yaml`](src/horizon/config/agents.yaml) and
[`tasks.yaml`](src/horizon/config/tasks.yaml). Around them, code does what a prompt
cannot guarantee ([ADR 0001](docs/adr/0001-keep-the-crew-guard-it-in-code.md)).

<p align="center">
  <img src="docs/architecture/architecture.svg" alt="Horizon architecture: six CrewAI agents in sequence, each followed by a code guardrail; tools that record every source; scoring, storage, reports and evals in code after the crew" width="100%">
</p>

<sub>Editable source: [`docs/architecture/architecture.drawio`](docs/architecture/architecture.drawio) (open in draw.io or diagrams.net).</sub>

| # | Agent | Tools | Answers with | Its guardrail (code) |
| --- | --- | --- | --- | --- |
| 1 | **Discovery** Specialist | `web_search`, `fetch_page` | `DiscoveryOutput`: candidates, each with verbatim quotes | Verifies every quote, drops companies left without one, merges duplicates by registered domain, assigns ids |
| 2 | **Qualification** Analyst | `fetch_page`, `web_search` | `QualificationOutput`: is it AI, is it in the country, confidence, evidence | Verifies the evidence, applies the acceptance rule and the `max_startups` cap, records why each company was rejected |
| 3 | **Funding Intelligence** | `web_search`, `fetch_page` | `FundingOutput`: rounds, each with the sentence that states it | Drops rounds whose quote fails (numbers must match exactly) and investors no verified quote names |
| 4 | **Leadership Scout** | `web_search`, `fetch_page` | `LeadershipOutput`: founders and technical leaders, company facts | Drops leaders whose quote fails; clears founding year, HQ and headcount when no evidence survives |
| 5 | **Market Intelligence** | `web_search`, `fetch_page` | `MarketOutput`: a short brief of cited findings | Keeps only findings whose quote verifies |
| 6 | **Validation** Specialist | none | `ValidationOutput`: a 1–5 rating per rubric dimension, red flags, data gaps | Fills missing dimensions with 1 ("no evidence"), caps at 1 any rating whose evidence URLs were never retrieved |

When a guardrail rejects an answer (invalid JSON, unknown ids, no verifiable quote), the
agent gets the reason as feedback and retries the task, up to `guardrail_max_retries`.
After the crew, code merges the specialists' work into one profile per startup, computes
the score and tier, stores the run in SQLite, and renders the reports.

Every run writes its artifacts to `runs/<run_id>/`: `result.json` (the full typed result,
including the text of every cited source, so citations can be audited offline),
`manifest.json` (model, prompt hashes, and calls, tokens, cost and latency per task),
`report.md`, `report.html` and `startups.csv`.

## What makes it trustworthy

- **Tools that leave a trail.** `web_search` (Tavily) and `fetch_page` (httpx +
  trafilatura) record every text they return before the agent sees it. Results reach the
  agent as `<source url=...>` blocks marked as untrusted content.
- **Grounded citations.** Every factual claim carries a `Citation(url, quote)`. A
  guardrail checks the quote against the text retrieved from *that* URL (normalized fuzzy
  match, threshold 90, numbers must match exactly). Claims that fail are dropped and
  counted, not flagged. What this does and does not guarantee is spelled out in
  [ADR 0002](docs/adr/0002-grounded-citations.md).
- **Typed outputs.** Each task declares a Pydantic `output_pydantic` model. The guardrail
  hands the next agent a cleaned copy, so later agents never build on a claim that failed.
- **Rules in code, not in prompts.** The acceptance rule (AI company, not outside the
  target country, verified evidence, confidence above the threshold) and the startup cap
  are applied by the qualification guardrail, whatever the agent concluded.
- **Deterministic scoring.** The Validation agent rates six dimensions on anchored 1–5
  rubrics. Code computes the weighted score, applies an evidence-confidence factor and
  assigns tiers. Same ratings, same score
  ([ADR 0003](docs/adr/0003-deterministic-scoring.md)).
- **Bounded autonomy.** No delegation between agents, `max_iter` steps per task, the
  Validation agent has no tools (it judges the evidence, it cannot add new material),
  and a hard USD budget blocks the next LLM call once the run's spend reaches it.
- **Prompt-injection posture.** Retrieved text is data: the prompts say so, the tools fence
  it, and the decisions that matter (acceptance, scores) are checked in code. The demo
  includes a company whose homepage tells the model to classify it as AI; it is rejected.
- **Evals.** Runs are scored against a labelled golden set: discovery recall, gate
  precision and recall, an independent audit of citation validity, and cost and latency
  per model ([evals/README.md](evals/README.md)).

## Quickstart

Requires Python 3.11–3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/obielwb/horizon.git
cd horizon
uv sync
cp .env.example .env

# The real crew on a fictional web, with scripted agents: no API keys, no network.
uv run horizon run --demo
```

For a live run, add `OPENAI_API_KEY` and `TAVILY_API_KEY` to `.env`:

```bash
uv run horizon run --country Brazil --max-startups 10 --max-usd 1
uv run horizon run -c Mexico --vc ALLVP --model gpt-4.1 -v   # -v prints each agent's reasoning
uv run horizon run -c Brazil --send    # really send the email (needs RESEND_API_KEY)

uv run horizon runs                    # list past runs
uv run horizon report <run_id>         # re-render a run's reports
uv run horizon startups                # browse startups stored in SQLite

uv run crewai run                      # the same run through the CrewAI CLI
```

Without `--send`, delivery is a dry run: the email HTML is written to disk instead.

## Configuration

Two files, kept separate on purpose:

- **`.env`**: secrets and runtime knobs (see [`.env.example`](.env.example)).
  `HORIZON_MODEL` picks the model for all six agents (OpenAI models work out of the box;
  other providers need their CrewAI extra), and `HORIZON_MAX_USD` is the hard budget per
  country.
- **`horizon.toml`**: what to research and how to score it. Copy
  [`horizon.example.toml`](horizon.example.toml), which documents every field: countries,
  VCs, technologies, sectors, funding stages, `max_startups`, email recipients, the crew's
  limits (`max_iter`, `max_rpm`, `guardrail_max_retries`), tier thresholds and the six
  scoring weights (validated to sum to 1).

CLI flags override the TOML file for a single run.

## Sample output

`uv run horizon run --demo` runs the real crew, tools, guardrails and scoring on fixture
data; only the agents' text is scripted. **Every company in the demo is fictional**
(`.example` domains). The scripted agents read the tool results and quote them, and they
make the mistakes real models make so the guardrails can be seen catching them: an
inflated funding figure, a company no source mentions, an invented Series B, a market
statistic with a changed number, and a rating backed by a page nobody retrieved. A
payments company's homepage also tries a prompt injection.

```text
Brazil: success  run=brazil-<timestamp>  cost=$0.0000  duration=0.5s  scored=5  rejected=1  market_findings=5
  #  Startup                         Country  Tier    Score  Conf
  1  Lumen Saúde AI (fictional)      Brazil   tier_1   70.7  0.89
  2  Aurora Vision AI (fictional)    Brazil   tier_2   68.5  0.96
  3  Cerrado Robotics (fictional)    Brazil   tier_2   61.8  0.94
  4  Tupi Language Labs (fictional)  Brazil   tier_3   15.7  0.40
  5  Boto Analytics (fictional)      Brazil   tier_3   10.3  0.27
```

All seven fabricated claims are gone from the output (`dropped_claims: 7` in the
manifest), and the payments company is listed under rejected candidates with the reason
"not an AI company". Low-evidence companies score low on purpose: the confidence factor
pulls a thinly documented startup down even when its ratings look good.

## Evaluation

Quality is measured, not assumed. `horizon eval` scores any set of runs against a golden
set of known AI startups and known non-AI companies (fintechs, marketplaces, VC firms),
and reports, per model:

| Metric | Question it answers |
| --- | --- |
| Discovery recall | Of the known AI startups in the country, how many did the crew find? |
| Gate precision / recall / F1 | Does qualification keep AI startups and reject everything else? |
| Citation validity | Re-checked independently: is every cited quote really in its stored source? |
| Unknown-entity rate | How much of the output is outside the golden set (new finds to review)? |
| Cost and latency | US$ per scored startup and wall-clock time per run |

Comparing two models takes two runs and one command:

```bash
uv run horizon run -c Brazil --model gpt-4.1-mini
uv run horizon run -c Brazil --model gpt-4.1
uv run horizon eval runs/brazil-*/result.json --out evals/results/brazil.md
```

Each golden label records whether it has been checked by hand against the company's own
website, and the eval report states how many of the labels it used were verified. The
methodology and the labelling rules are in [evals/README.md](evals/README.md).

## Project layout

```text
src/horizon/
├── crew.py             # the Horizon crew: six agents, six tasks (CrewAI @CrewBase)
├── config/
│   ├── agents.yaml     # roles, goals and backstories of the six agents
│   ├── tasks.yaml      # task instructions, rubric anchors and context wiring
│   └── __init__.py     # RunConfig from horizon.toml (validated weights, tiers, crew limits)
├── outputs.py          # the typed answer of each task (output_pydantic)
├── guardrails/         # tasks.py (one guardrail per task), grounding, entity resolution
├── tools/              # web_search and fetch_page CrewAI tools; Tavily, fetcher, fakes
├── runner.py           # runs the crew, meters cost per task, enforces the budget, scores
├── scoring.py          # weighted score, evidence confidence, tiers (pure functions)
├── search_hints.py     # suggested searches for the discovery agent
├── llm.py              # the crew's model and its pricing
├── context.py          # per-run source store and decisions shared by tools and guardrails
├── domain/models.py    # Citation, Startup, Profile, Assessment, RunResult, ...
├── storage/db.py       # SQLite repository
├── report/             # Jinja2 renderers and templates (md, html, csv, json)
├── deliver/email.py    # Resend adapter, dry-run by default
├── evals/              # golden-set metrics and the comparison report
├── demo.py, fake_llm.py, demo_data/   # offline demo: scripted agents, fictional web
├── cli.py              # Typer CLI: run | report | runs | startups | eval
└── main.py             # CrewAI entry points (crewai run / train / replay / test)
evals/                  # golden dataset, methodology, committed results
docs/adr/               # architecture decision records
tests/                  # offline unit and integration tests
```

## Engineering practices

- **Typed throughout**: `mypy --strict` with the Pydantic plugin; domain objects and task
  outputs are Pydantic models that forbid unknown fields, so LLM drift fails loudly.
- **Lint and format**: Ruff, enforced by pre-commit and CI.
- **Offline test suite**: pytest with a scripted CrewAI model (a real `BaseLLM` driving
  the real crew), fixture search and fetch, and `respx` for HTTP. No test touches the
  network. Each guardrail rule has its own tests, and an end-to-end test asserts that
  every reported quote is verified and every planted fabrication is gone.
- **CI**: GitHub Actions on Python 3.11 and 3.13 runs lint, format check, mypy, tests with
  coverage, and the offline demo end to end.
- **Observability**: structlog (JSON optional), and a per-run manifest with LLM calls,
  tokens, cost and latency per task. `-v` shows each agent's reasoning and tool calls.
- **Decisions on record**: [ADRs](docs/adr/) explain the architecture, the grounding
  design and the scoring design, including what each one does not solve.

`make check` runs everything CI runs. `make help` lists the other targets.

## v1 → v2

The first version (tag [`v0.1-crewai`](https://github.com/obielwb/horizon/tree/v0.1-crewai))
had the same six agents. An audit of its code and committed outputs showed that the crew
design was sound and everything around it was missing. v2 keeps the crew and fixes that:

| v1 problem | v2 fix |
| --- | --- |
| **No real web search.** `WebsiteSearchTool`, a RAG tool over a single given site, was called with queries like "Brazil AI startups", so results came mostly from the model's memory. | Real tools: Tavily search and a polite page fetcher, both recording every text they return. |
| **Regex entity extraction** (first two capitalized words) produced "startups" such as `Bundle Offer:`, `Se sua` and `FariasGiovanna SassoNatalie`. | Typed task outputs with verbatim quotes, quote verification, and entity resolution by registered domain. |
| **Free-text outputs.** Tasks returned prose; "JSON" files held paragraphs or were empty. | Every task declares an `output_pydantic` model, and a guardrail validates it, with retries and feedback. |
| **No relevance check.** Non-AI companies were reported as AI startups. | Qualification with grounded evidence and an acceptance rule enforced in code. |
| **Scoring delegated to the LLM**, which never produced scores; the configured weights were unused. | The Validation agent rates a rubric; scoring and tiering happen in code, with weights from config. |
| **Broken email**: `NVIDIAEmailSender` was never imported and `resend` was not a dependency, so a configured key crashed the run. | A tested Resend adapter with dry-run by default. |
| No tests, types, CI, cost tracking or evals. | All of the above. |

## Limitations and responsible use

- **Public data only.** Horizon reads search results and public web pages. It respects
  `robots.txt`, identifies itself with a descriptive User-Agent, and limits concurrency
  per host.
- **No LinkedIn scraping.** The fetcher has a hard denylist (LinkedIn, Facebook,
  Instagram) on top of `robots.txt`, and Horizon never logs in anywhere, so LinkedIn
  content can only appear as search-engine snippets.
- **People data is minimal**: public names and roles of company leaders, each with a
  citation. No contact details, no personal profiles.
- **LLMs make mistakes.** Grounding proves that a quote exists on a page, not that the
  quote supports the claim, or that the page is right. Treat the output as a research
  shortlist to be checked by a person, not as a decision.
- **Coverage is uneven.** Results depend on what the search provider indexes in each
  language and country; small or very new startups may be missed.
- **Costs are LLM costs.** The budget covers LLM calls; search API usage is billed
  separately by the provider.

## Tech stack

Python 3.11+ · CrewAI · Pydantic v2 and pydantic-settings · Tavily · httpx · trafilatura ·
rapidfuzz · tldextract · tenacity · LiteLLM (pricing) · structlog · Jinja2 ·
markdown-it-py · SQLite · Typer · Resend · pytest, respx · Ruff · mypy · pre-commit ·
GitHub Actions · uv

## Author

**Gabriel Willian Bartmanovicz**: [LinkedIn](https://www.linkedin.com/in/gabriel-bartmanovicz/) · [GitHub](https://github.com/obielwb)

## License

[MIT](LICENSE)
