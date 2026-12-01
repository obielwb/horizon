"""Grounding: the trust boundary between agent output and the report.

Every claim an agent makes must carry a citation, a quote tagged with the URL it
was copied from. This module checks each quote against the text the crew's
tools actually retrieved from that URL (:class:`~horizon.context.SourceStore`)
and removes whatever cannot be found. A claim survives only if a reader could
open the cited page and see the quote.

Matching is deliberately tolerant of formatting noise (case, whitespace, curly
quotes, accents, a typo) but intolerant of changed numbers. "US$ 50 million"
never verifies against a source saying "US$ 5 million".
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from typing import TypeVar

import structlog
from rapidfuzz import fuzz

from horizon.context import SourceStore
from horizon.domain.models import Candidate, Citation, FundingRound, Leader, MarketFinding

log = structlog.get_logger(__name__)

MIN_QUOTE_CHARS = 12
"""Shorter quotes ("AI startup", "Brazil") occur in almost any page, so they
prove nothing about the claim and are rejected as unverifiable."""

DEFAULT_THRESHOLD = 90.0

# Profile facts that are claims about the company. Used to mark what is missing.
PROFILE_FACT_FIELDS: tuple[str, ...] = (
    "product_summary",
    "ai_capabilities",
    "gpu_workload_signals",
    "founded_year",
    "headquarters",
    "employee_range",
    "funding_rounds",
    "leaders",
)

_TYPOGRAPHY = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "‚": "'",
        "“": '"',
        "”": '"',
        "„": '"',
        "«": '"',
        "»": '"',
        "‐": "-",
        "‑": "-",
        "–": "-",
        "—": "-",
    }
)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")

Claim = TypeVar("Claim", FundingRound, Leader, MarketFinding)
CandidateT = TypeVar("CandidateT", bound=Candidate)


# --------------------------------------------------------------------------- quote matching


def normalize_text(text: str) -> str:
    """Fold away differences that do not change meaning.

    NFKD + dropping combining marks turns "inteligência" into "inteligencia"
    and "…" into "...", curly quotes and dashes become ASCII, case is folded
    and whitespace runs collapse to one space.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(stripped.translate(_TYPOGRAPHY).casefold().split())


def _trim_quote(quote: str) -> str:
    """Remove wrapping quote marks and ellipses the model adds around excerpts."""
    trimmed = quote.strip().strip("\"'").strip()
    trimmed = trimmed.removeprefix("...").removesuffix("...")
    return trimmed.strip()


def _widen_to_words(text: str, start: int, end: int) -> str:
    """Extend ``text[start:end]`` to whole words, so a number cut by the
    alignment window ("202" from "2023") is compared in full."""
    while start > 0 and text[start - 1].isalnum():
        start -= 1
    while end < len(text) and text[end].isalnum():
        end += 1
    return text[start:end]


def _same_numbers(needle: str, haystack: str, start: int, end: int) -> bool:
    window = _widen_to_words(haystack, start, end)
    return _NUMBER.findall(needle) == _NUMBER.findall(window)


def quote_in_text(quote: str, text: str, threshold: float = DEFAULT_THRESHOLD) -> bool:
    """True if ``quote`` appears in ``text``, verbatim or nearly so.

    1. Both sides are normalized (:func:`normalize_text`).
    2. Quotes shorter than :data:`MIN_QUOTE_CHARS` are rejected outright.
    3. An exact substring match is accepted.
    4. Otherwise the best-aligned window of ``text`` must reach ``threshold``
       on ``rapidfuzz.fuzz.partial_ratio``.

    Either way, the matched passage (widened to whole words) must contain
    exactly the same numbers as the quote. A one-digit edit scores ~97 on
    fuzzy matching, and "in 202" is a substring of "in 2023", yet both turn a
    true claim into a false one.
    """
    needle = normalize_text(_trim_quote(quote))
    haystack = normalize_text(text)
    if len(needle) < MIN_QUOTE_CHARS:
        return False
    exact = (m.start() for m in re.finditer(re.escape(needle), haystack))
    if any(_same_numbers(needle, haystack, i, i + len(needle)) for i in exact):
        return True
    alignment = fuzz.partial_ratio_alignment(needle, haystack, score_cutoff=threshold)
    return alignment is not None and _same_numbers(
        needle, haystack, alignment.dest_start, alignment.dest_end
    )


def verify_citation(citation: Citation, sources: SourceStore) -> Citation:
    """Return a copy of ``citation`` with ``verified`` recomputed.

    The flag the model sent is ignored: only a quote found in the text
    retrieved from *the cited URL* counts. A correct quote attributed to the
    wrong page fails, because the report links readers to that page.
    """
    source = sources.get(citation.url)
    verified = source is not None and quote_in_text(citation.quote, source.text)
    return citation.model_copy(update={"verified": verified})


def keep_verified(
    citations: Iterable[Citation], sources: SourceStore
) -> tuple[list[Citation], int]:
    """Verified citations (in order), plus how many were dropped."""
    checked = [verify_citation(c, sources) for c in citations]
    kept = [c for c in checked if c.verified]
    return kept, len(checked) - len(kept)


# --------------------------------------------------------------------------- candidates


def ground_candidates(candidates: Sequence[CandidateT], sources: SourceStore) -> list[CandidateT]:
    """Keep only verified evidence; drop candidates left with none.

    A company we cannot quote a single retrievable sentence about is exactly
    the kind of junk entity (a mangled name, a hallucination) v1 reported.
    Works for subclasses of :class:`Candidate` too: copies keep their type.
    """
    grounded: list[CandidateT] = []
    for candidate in candidates:
        evidence, dropped = keep_verified(candidate.evidence, sources)
        if dropped:
            log.info("ground.dropped_quotes", candidate=candidate.name, dropped=dropped)
        if evidence:
            grounded.append(candidate.model_copy(update={"evidence": evidence}))
        else:
            log.info("ground.dropped_candidate", candidate=candidate.name)
    return grounded


# --------------------------------------------------------------------------- structured claims


def keep_supported(claims: Iterable[Claim], sources: SourceStore) -> tuple[list[Claim], int]:
    """Claims that carry their own citation (a funding round, a leader, a market
    finding) live or die with their quote. Returns the kept claims, with
    ``verified`` set, and how many were dropped."""
    kept: list[Claim] = []
    dropped = 0
    for claim in claims:
        citation = verify_citation(claim.citation, sources)
        if citation.verified:
            kept.append(claim.model_copy(update={"citation": citation}))
        else:
            dropped += 1
    return kept, dropped


def is_filled(value: object) -> bool:
    """True for a profile field holding a claim (not None, "" or an empty list)."""
    return value is not None and value != "" and value != []
