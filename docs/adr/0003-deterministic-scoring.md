# ADR 0003: LLM as rubric judge, scoring in code

- **Status:** Accepted
- **Date:** 2026-12-04

## Context

v1 asked the LLM to produce final scores. The validation agent returned prose and
**never produced a score**; `Config.SCORING_WEIGHTS` existed but nothing used it. Even when
a model does return a number, a holistic "rate this startup 0–100" drifts between runs,
cannot be explained, and quietly mixes "strong company" with "lots of text about it".

Models are good at reading evidence against clear criteria. They are bad at arithmetic,
at keeping a scale consistent across items, and at saying "I don't know".

## Decision

1. **The Validation agent rates; it does not score.** Its task asks for an integer 1–5 on six
   dimensions (`technology_innovation`, `market_potential`, `team_strength`,
   `funding_attractiveness`, `nvidia_alignment`, `traction`), each with a rationale and
   the URLs of the evidence used. The rubric anchors 1, 3 and 5 with concrete descriptions
   (`src/horizon/config/tasks.yaml`, `validation_and_scoring_task`).
2. **Absence of evidence is 1, not 3.** A rating above 1 must list evidence URLs, and code
   enforces it in the task guardrail: a score above 1 whose URLs are not pages the crew
   retrieved is reset to 1.
3. **Scoring is a documented formula** (`src/horizon/scoring.py`):
   - each rating maps linearly to points: 1 → 0, 3 → 50, 5 → 100;
   - `weighted = Σ weight_d × points_d`, with weights from config that must cover all six
     dimensions and sum to 1;
   - `confidence ∈ [0, 1]` is the mean of four evidence-coverage ratios: verified
     citations (/6), distinct source domains (/3), filled profile fields, and dimensions
     whose rating cites evidence;
   - `final = weighted × (0.5 + 0.5 × confidence)`;
   - tiers come from config thresholds (`tier_1_min`, `tier_2_min`) applied to the
     rounded final score.
4. **Weights and thresholds are configuration**, in `horizon.toml` under `[scoring]`.

## Consequences

- **Reproducible.** Given the same ratings and evidence, the score is identical. The
  ratings themselves can still vary between live runs (temperature 0 reduces but does not
  remove model variance); the formula adds no variance of its own.
- **Explainable.** A report can show each dimension's rating, rationale and evidence, and
  how much the confidence factor took off. "Why is this tier 2?" has an answer.
- **Thin evidence costs points.** A startup rated highly on two quotes from one page keeps
  about half its weighted score; a well-documented one keeps all of it. Because ratings
  are multiplied, not added, volume of evidence cannot lift a weak company above a strong
  one.
- **Policy changes are cheap and visible.** Re-weighting dimensions is a config change,
  covered by unit tests, and does not require re-running the LLM.
- **Unit-testable.** Scoring is pure functions with no I/O.
- The 1–5 scale is coarse, so ties are common. That is honest: the evidence rarely
  supports finer distinctions.
- The confidence formula measures coverage, not truth. A company with many consistent
  but wrong sources scores high confidence. Grounding (ADR 0002) and human review cover
  part of that gap.

## Alternatives considered

- **LLM outputs a 0–100 score directly.** Rejected: unstable, unexplainable, and it was
  the v1 failure.
- **Pairwise ranking by the LLM.** Gives good relative order, but costs O(n²) calls and
  produces no absolute tiers or per-dimension explanation.
- **Ask the LLM for its own confidence.** Self-reported confidence is poorly calibrated.
  Confidence is measured from the evidence instead.
- **Drop low-confidence companies.** Rejected: an under-documented early-stage startup is
  exactly what a scouting tool should surface. It stays in the list with a lower score and
  a visible confidence value.
