<p align="center">
  <strong><a href="https://www.inteli.edu.br/">Inteli — Instituto de Tecnologia e Liderança</a></strong>
  · Challenge partner:
  <strong><a href="https://www.nvidia.com/en-us/startups/">NVIDIA Inception</a></strong>
</p>

# Horizon

**A multi-agent system that discovers, qualifies, and scores AI startups in Latin America for the NVIDIA Inception program.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue.svg)](https://www.python.org/downloads/)
[![CrewAI](https://img.shields.io/badge/CrewAI-0.186-green)](https://crewai.com/)

> **Origin:** built for the NVIDIA Inception challenge of the Inteli Academy Challenge. This is an academic project, not an official NVIDIA product.

## The problem

Information about Latin American AI startups is scattered across VC portfolios, accelerator lists, news, LinkedIn, and company websites. Mapping which companies are a good fit for NVIDIA Inception (real AI products, GPU/CUDA workloads, credible investors) is slow, manual work that has to be redone country by country.

## What Horizon does

Given a target country (and optionally a list of VC firms to focus on), Horizon runs a pipeline of six specialized LLM agents that turns scattered public data into a structured, scored report and emails it to the team.

```mermaid
flowchart LR
  IN["Country + target VCs"] --> D["1 · Discovery<br/>find AI startups"]
  D --> Q["2 · Qualification<br/>tech & GPU/CUDA fit"]
  Q --> F["3 · Funding intelligence<br/>rounds & investor quality"]
  F --> L["4 · Leadership scout<br/>CTOs & technical team"]
  L --> M["5 · Market intelligence<br/>country ecosystem"]
  M --> V["6 · Validation & scoring"]
  V --> DB[("JSON startup database<br/>deduplicated")]
  V --> R["JSON + Markdown reports"]
  R --> E["Newsletter via Resend"]
```

| Agent | Responsibility |
| --- | --- |
| Discovery | Finds early- and growth-stage AI startups through web search, VC portfolios, and accelerator lists |
| Qualification | Assesses the AI technology, product maturity, and alignment with the NVIDIA stack (GPU, CUDA) |
| Funding intelligence | Researches funding rounds, investors, and investor quality |
| Leadership scout | Profiles technical leaders and the strength of the engineering team |
| Market intelligence | Analyzes the country's AI ecosystem: competition, trends, and gaps |
| Validation & scoring | Cross-checks the collected data and scores each startup on innovation, market potential, NVIDIA alignment, and investment attractiveness |

## Highlights

- **Sequential multi-agent orchestration** with CrewAI. Agent roles and tasks are declared in YAML ([`agents.yaml`](src/horizon/config/agents.yaml), [`tasks.yaml`](src/horizon/config/tasks.yaml)), so prompts can be tuned without code changes.
- **Custom tools** ([`startup_discovery_tools.py`](src/horizon/tools/startup_discovery_tools.py)): `StartupDiscoveryTool`, `CompanyAnalysisTool` (website scraping with keyword-based AI and business-model signals), `FundingResearchTool`, and `LinkedInSearchTool`.
- **Multi-country runs**: one country, or several in a single run with consolidated output.
- **Persistent, deduplicated startup database** in JSON ([`database.py`](src/horizon/utils/database.py)), so repeated runs build on earlier ones.
- **Automated delivery**: results go out as an HTML newsletter through the Resend API.

## Sample output

Real runs for Brazil, Mexico, and Argentina are kept in [`outputs/`](outputs/), for example:

- [Brazil summary report](outputs/nvidia_inception_brazil_20250918_230233_summary.md)
- [Mexico summary report](outputs/nvidia_inception_mexico_20250916_133804_summary.md)
- [Consolidated multi-country report](outputs/nvidia_inception_consolidated_20250916_134634_consolidated.md)

LLM agents produced these reports from public web data. Check them against primary sources before using them for decisions.

## Getting started

**Prerequisites:** Python 3.10–3.13, [uv](https://docs.astral.sh/uv/), an OpenAI API key, and optionally a [Resend](https://resend.com/) API key for email.

```bash
git clone https://github.com/obielwb/horizon.git
cd horizon
uv sync
```

Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=your-openai-key
RESEND_API_KEY=your-resend-key   # optional; without it, Horizon skips email
```

Pick target countries, focus VCs, and newsletter recipients in [`src/horizon/main.py`](src/horizon/main.py), then run:

```bash
uv run crewai run
```

Test email delivery on its own:

```bash
uv run python src/horizon/utils/email_tester.py
```

## Project layout

```text
src/horizon/
├── main.py              # entry point: countries, VCs, recipients
├── crew.py              # agent/task wiring and the sequential crew
├── config/              # agents.yaml, tasks.yaml, settings (countries, sectors, VCs)
├── tools/               # custom CrewAI tools for discovery, scraping, funding, LinkedIn
├── utils/               # JSON database and email tester
└── resend_client.py     # newsletter delivery
outputs/                 # sample reports from real runs
```

## Tech stack

Python · CrewAI · OpenAI · BeautifulSoup · Requests · pandas · Resend · uv

## Author

**Gabriel Willian Bartmanovicz**: [LinkedIn](https://www.linkedin.com/in/gabriel-bartmanovicz/) · [GitHub](https://github.com/obielwb)

## License

[MIT](LICENSE)
