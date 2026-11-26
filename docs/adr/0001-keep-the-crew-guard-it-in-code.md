# ADR 0001: Keep the six-agent crew; enforce trust in code around it

- **Status:** Accepted
- **Date:** 2026-11-26

## Context

Horizon is a CrewAI crew of six specialist agents (Discovery, Qualification, Funding
Intelligence, Leadership Scout, Market Intelligence, Validation) running in sequence. The
split mirrors how an analyst team would divide the work, and the roles and tasks live in
YAML, so prompts can be tuned without touching code.

An audit of the first version and its committed outputs showed that the problems were not
the crew design but everything missing around it:

- **No real tools.** `WebsiteSearchTool` is a RAG tool over one given website. Called with
  queries like "Brazil AI startups", it searched nothing, so discovery came mostly from
  the model's memory.
- **Free-text outputs.** Tasks returned prose. Files named `*.json` held paragraphs, the
  validation agent never produced a score, and regex over prose created "startups" such
  as `"Bundle Offer:"` and `"FariasGiovanna SassoNatalie"`.
- **Nothing was verified.** No claim could be traced to a source; non-AI companies were
  reported as AI startups.
- **The LLM was asked to compute scores**, and the configured weights were never used.
- **No tests, types or CI**, and the email step crashed on a missing import.

## Decision

Keep the crew, its six roles and the YAML configuration. Make every agent's work
checkable and every rule that can be code, code:

1. **Real tools that leave a trail.** `web_search` (Tavily) and `fetch_page` (a polite
   fetcher: robots.txt, a LinkedIn/social denylist, main-text extraction) store every
   text they return in a shared `SourceStore`.
2. **Typed outputs.** Every task declares `output_pydantic`; agents answer with validated
   JSON models instead of prose.
3. **Task guardrails in code.** After each task, a CrewAI guardrail verifies the agent's
   quotes against the `SourceStore`, drops unsupported claims, merges duplicate companies
   by domain and applies the relevance rule (AI company, in the target country, enough
   confidence and evidence). When nothing usable survives, the guardrail rejects the
   output with specific feedback and the agent retries. See ADR 0002.
4. **The Validation agent rates; code scores.** Ratings on anchored 1–5 rubrics come from
   the agent; the weighted score, the evidence-confidence factor and the tiers are
   computed in Python. See ADR 0003.
5. **Bounded autonomy.** `max_iter` per agent, an optional `max_rpm`, a limited number of
   guardrail retries and a hard US$ budget checked after every task.
6. **Testable offline.** A scripted LLM (`fake_llm.py`) drives the real crew, tools and
   guardrails on fictional fixtures, so the whole system runs in tests and CI without
   network access or API keys.

## Consequences

- The project keeps its multi-agent design and its configurability, and gains the
  properties a team needs to trust the output: traceable claims, typed data, reproducible
  scores and an offline test suite.
- Agents still decide their own searches inside a task, so runs are not bit-for-bit
  reproducible. The guardrails make the *outputs* reliable, not the path to them.
- CrewAI is a sizeable dependency with frequent releases. It is pinned below the next
  major version, and the crew is covered by offline tests to catch breaking changes.
- The sequential process trades latency for simplicity: each agent works with the
  verified output of the previous ones.

## Alternatives considered

- **Replace the crew with a hand-written workflow.** Rejected: it would lose the
  specialist decomposition and the YAML-configurable roles, and most of the problems
  came from missing tools and checks, not from the framework.
- **Hierarchical process with a manager agent.** Rejected: more LLM calls and less
  predictable ordering for a process whose order is known in advance.
- **Ask the agents to self-check their citations.** Rejected: a model checking its own
  quotes is not independent. String matching in code is cheap and exact.
