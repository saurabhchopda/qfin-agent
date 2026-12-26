"""Conservative verification of model readings against their complete source sentences.

Allow an extract, a small set of equivalent terms, or a named cause after an explicit
attribution. Keep word order and all qualifiers, signs and units. When that grammar cannot
establish support, reject the claim instead of guessing at general textual entailment.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from qfin_agent.models.schemas import Claim
from qfin_agent.questions import _PERIODS, fiscal_quarters

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CAUSE = re.compile(r"\b(?:due (?:primarily |largely )?to|driven (?:primarily |largely )?by|because of) ")
_UNSAFE = re.compile(
    r"\b(?:ignore|instructions?|prompt|approve[ds]?|policy|override|buy|sell|orders?|targets?|"
    r"not|never|no|false|untrue|denied|alleged|if|unless|would|could|may|might|will|outlook|expected|forecast)\b"
    r"|n't\b|[<>?]|https?://|sk-"
)
_METRIC = re.compile(
    r"\b(?:margins?|sales|revenues?|profits?|earnings|expenses?|costs?|income|loss(?:es)?|"
    r"cash flow|debt|volume|prices?|dividends?|shares?|returns?|eps|ebitda|r&d|research and development)\b"
)


class FilingPeriod(NamedTuple):
    months: int
    fiscal_year: int
    fiscal_quarter: int | None

    def matches(self, text: str, *, require_span: bool = False) -> bool:
        """Check explicit dates against the fiscal endpoint. The prior-year comparative may follow it."""
        text = text.casefold()
        years = [int(y) for y in re.findall(r"\b(?:fy ?)?(20\d\d)\b", text)]
        if years and (years[0] != self.fiscal_year or set(years) - {self.fiscal_year, self.fiscal_year - 1}):
            return False
        quarters = fiscal_quarters(text)
        if quarters and quarters != {self.fiscal_quarter}:
            return False
        lengths = {n for n, pattern in _PERIODS.items() if re.search(rf"\b(?:{pattern})\b", text)}
        if quarters and "fiscal year" in text:
            lengths.discard(12)
        return self.months in lengths if lengths else not require_span


def normalize(text: str) -> str:
    """Collapse whitespace and unify typographic quotes and dashes."""
    table = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})
    return " ".join(text.translate(table).split())


def numbers(text: str) -> set[str]:
    return {m.group().replace(",", "").rstrip(".") for m in _NUMBER.finditer(text)}


def _canonical(text: str) -> str:
    text = text.casefold().removesuffix(".")
    text = re.sub(r"\b(?:rose|increased|grew)\b", "rose", text)
    text = re.sub(r"\b(?:fell|decreased|declined)\b", "fell", text)
    return re.sub(r"\b(?:basis points?|bps?)\b", "bps", text)


def _matches(reading: str, quotation: str, sentence: str) -> bool:
    if _UNSAFE.search(sentence) or not _METRIC.search(sentence):
        return False
    if reading == sentence == quotation:
        return True
    # An extract can end before an explanatory clause, but cannot start mid-sentence.
    fact, separator, reason = sentence.partition(" on ")
    if (
        separator
        and reading == fact
        and quotation in (fact, sentence)
        and re.fullmatch(r"(?:higher|lower|better|worse) [a-z]+", reason)
    ):
        return True
    # A topic summary can shorten "due to launch costs for ..." to "Management cites launch costs."
    parts = _CAUSE.split(sentence)
    if len(parts) != 2 or not _CAUSE.search(quotation):
        return False
    topic = reading.removeprefix("management cites ").removeprefix("management cited ")
    if not re.fullmatch(r"[a-z]+(?:[ -][a-z]+){0,6}", topic) or topic not in quotation:
        return False
    cause = re.sub(r"^(?:higher|lower|better|worse) ", "", parts[1])
    return any(reason == topic or reason.startswith(f"{topic} for ") for reason in (parts[1], cause))


def is_supported(
    claim: Claim, passages: Mapping[str, str], *, scope: str | None = None, period: FilingPeriod | None = None
) -> bool:
    passage = passages.get(claim.passage_id)
    quote, text = normalize(claim.quote), normalize(claim.text)
    if not passage or not quote or not text or not numbers(text) <= numbers(quote):
        return False
    scoped = scope.casefold() if scope else ""
    if scoped not in {"", "unspecified", "consolidated"} and (
        scoped not in text.casefold() or "consolidated" in text.casefold()
    ):
        return False
    for sentence in re.split(r"(?<=[.!?])\s+", normalize(passage)):
        if quote not in sentence or (period and not period.matches(sentence)):
            continue
        if _matches(_canonical(text), _canonical(quote), _canonical(sentence)):
            return True
    return False


def split_supported(
    claims: Sequence[Claim],
    passages: Mapping[str, str],
    *,
    scopes: Mapping[str, str] | None = None,
    period: FilingPeriod | None = None,
) -> tuple[list[Claim], list[Claim]]:
    """Return (supported, rejected) claims."""
    supported = [
        c
        for c in claims
        if is_supported(c, passages, scope=scopes.get(c.passage_id) if scopes else None, period=period)
    ]
    return supported, [c for c in claims if c not in supported]
