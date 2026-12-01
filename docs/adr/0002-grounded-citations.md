# ADR 0002: Grounded citations, verified in code

- **Status:** Accepted
- **Date:** 2026-12-02

## Context

v1 had no real web search: CrewAI's `WebsiteSearchTool` (a RAG tool over one given site)
was called with queries like "Brazil AI startups", so discovery came mostly from the
model's memory. Nothing in a v1 report could be traced to a source, and some claims were
wrong (non-AI companies reported as AI startups).

For a list that a program team uses to contact companies, every claim has to be checkable
by a person in seconds. Asking the model to "cite sources" is not enough: models produce
plausible URLs and paraphrases that do not appear on the page.

## Decision

1. **Every factual claim carries a `Citation(url, quote)`.** The quote is a short excerpt
   (≤ 300 characters) that the prompt requires to be copied verbatim, never paraphrased.
   This applies to every agent's output: discovery mentions, qualification evidence,
   funding rounds, leaders, market findings.
2. **Claims can only cite text the crew retrieved.** The agents' `web_search` and
   `fetch_page` tools store every result and page in a `SourceStore` keyed by URL. A citation to a URL that is not in the store
   fails.
3. **Code verifies each quote** (`horizon.guardrails.grounding.quote_in_text`), inside a
   CrewAI task guardrail that runs after each agent's task, and sets `Citation.verified`.
   The LLM never sets it. If nothing an agent produced survives, the guardrail rejects
   the output with feedback and the agent retries.
   - Both sides are normalized: Unicode NFKD with accents removed, curly quotes and dashes
     made ASCII, case folded, whitespace collapsed. Wrapping quote marks and ellipses are
     trimmed.
   - Quotes shorter than 12 characters are rejected: "AI startup" appears on almost any
     page and proves nothing.
   - An exact substring match passes. Otherwise the best-aligned window must reach
     `rapidfuzz.fuzz.partial_ratio ≥ 90` **and** contain exactly the same numbers as the
     quote.
4. **Unverified claims are removed, not flagged.** A funding round or leader whose quote
   fails is dropped; a profile field with no supporting citation is listed in
   `missing_fields`. The qualification guardrail requires at least one verified quote to
   accept a company.
5. **The evals re-check it independently.** `horizon eval` recomputes every citation in a
   run's `result.json` against the stored source text, and counts any citation the
   crew marked verified that fails (see `evals/README.md`).

### Why a threshold of 90, and the number rule

Scraped text differs from what the model copies in harmless ways: extraction artefacts,
a dropped accent, an em dash turned into a hyphen, one typo. An exact-match rule would
reject many true citations. Below about 90, partial-ratio matches start to accept
different sentences that share most of their words. The number rule closes the dangerous
gap: changing "US$ 5 million" to "US$ 50 million" scores about 97 on partial ratio but
turns a true claim into a false one, so numbers must match exactly.

## Consequences

What this **guarantees**:

- Every citation in a report points to a page Horizon actually retrieved during the run,
  and the quoted words (modulo formatting and one or two typos) are on that page.
- Numeric claims (amounts, years, headcounts) in a quote are exactly what the page says.
- A reader can check any claim by opening the URL and searching for the quote.

What it does **not** guarantee:

- **That the quote supports the claim.** The quote can be real and misread: a page saying
  "we plan to raise a Series A" can be cited for "raised a Series A". Entailment is still
  judged by the LLM and checked by humans on a sample.
- **That the source is right.** A real quote from an outdated or wrong article is still
  wrong. The confidence score rewards corroboration across distinct domains for this
  reason (ADR 0003).
- **That the quote is about this company.** A listicle mentioning several startups can be
  quoted for the wrong one. Entity resolution and the gate reduce this; they do not
  eliminate it.
- **That the page still says it.** Pages change. Run artifacts keep the retrieved text, so
  a claim stays auditable against what was read at the time.

Costs: prompts are longer (they must show sources) and some true claims are dropped when
the model paraphrases instead of copying. We prefer a shorter profile with
`missing_fields` over a fuller one with unverifiable claims.

## Alternatives considered

- **Trust model-provided citations.** Rejected: unverifiable, and the main v1 failure.
- **Exact substring match only.** Rejected: too brittle against extraction noise; it
  drops many correct citations.
- **Embedding similarity between claim and page.** Measures topical similarity, not
  presence. A paraphrase with a changed number would pass.
- **LLM-as-verifier ("does this page support this claim?").** Useful for entailment and a
  candidate future addition, but it is another probabilistic step. The presence check
  stays deterministic, cheap and auditable, and an entailment check would sit on top of it,
  not replace it.
