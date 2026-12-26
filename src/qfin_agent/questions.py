"""Rule-based question routing. It either resolves metric, issuer and period, or says what is missing."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from qfin_agent.evidence.models import Issuer
from qfin_agent.margins import Metric

_METRICS: dict[Metric, str] = {
    "operating_margin": r"operating (?:profit )?margins?|operating profitability",
    "gross_margin": r"gross (?:profit )?margins?",
}
_PERIODS: dict[int, str] = {
    3: r"quarter(?:ly)?|three[- ]months?|3[- ]months?|q[1-4]",
    6: r"six[- ]months?|6[- ]months?|half[- ]year|first half",
    9: r"nine[- ]months?|9[- ]months?",
    12: r"annual(?:ly)?|full[- ]year|twelve[- ]months?|12[- ]months?|fiscal year",
}
_YEAR_TO_DATE = r"year[- ]to[- ]date|ytd"
_SEQUENTIAL = r"sequential(?:ly)?|quarter[- ]over[- ]quarter|qoq|previous quarter|prior quarter|last quarter"
_EXPLAIN = r"why|explain|cause[ds]?|driv(?:e|es|en|er|ers)|reasons?|management (?:say|said|comment)|attribut"


class Interpretation(BaseModel):
    """What the question asks for. `status` says whether it can be answered as written."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "clarify", "unsupported"]
    issuer: Issuer | None = None
    metric: Metric | None = None
    months: int | None = None
    year_to_date: bool = False
    fiscal_year: int | None = None
    fiscal_quarter: int | None = None
    wants_explanation: bool = False
    message: str = ""
    options: list[str] = Field(default_factory=list)


def _has(pattern: str, text: str) -> bool:
    return re.search(rf"\b(?:{pattern})\b", text) is not None


def requested_direction(question: str, metric: Metric) -> str | None:
    """Identify the predicate of a simple yes/no question about this specific margin.

    If the wording adds a threshold, cause, second predicate or negation, a factual headline is
    safer. Answering "yes" could otherwise attest to much more than the observed movement.
    """
    text = " ".join(question.casefold().split()).removesuffix("?")
    if not re.match(r"^(?:did|is|are|was|were|has|have|had) ", text):
        return None
    subject = re.search(rf"\b(?:{_METRICS[metric]})\b ", text)
    if not subject or _has(r"no|not|never|why|how|and|or|despite|because|without", text):
        return None
    predicate = text[subject.end() :]
    directions = {
        "improved": r"improved?|rise|risen|rose|increased?|grow|grown|grew|expand(?:ed)?|higher|up|go up",
        "declined": r"declined?|fall|fallen|fell|decreased?|drop(?:ped)?|contract(?:ed)?|lower|down|go down",
        "unchanged": r"(?:(?:stay(?:ed)?|remain(?:ed)?) )?(?:flat|unchanged|the same)",
    }
    # Only permit period qualifiers around the requested movement.
    period = "|".join([*_PERIODS.values(), _YEAR_TO_DATE, r"year[- ]over[- ]year|yoy|(?:fy ?)?20\d\d"])
    when = rf"(?:(?:in|during|over|for) )?(?:the )?(?:{period})(?: (?:of )?(?:fiscal (?:year )?)?20\d\d)?"
    for direction, verbs in directions.items():
        if re.fullmatch(rf"(?:{when} )?(?:also )?(?:{verbs})(?: {when})?", predicate):
            return direction
    return None


def is_named(issuer: Issuer, question: str) -> bool:
    """Match a name or alias in any case, or the ticker in upper case."""
    names = [issuer.name, *issuer.aliases]
    if any(_has(re.escape(name.lower()), question.lower()) for name in names):
        return True
    return re.search(rf"(?<![A-Za-z]){re.escape(issuer.ticker)}(?![A-Za-z])", question) is not None


def fiscal_quarters(text: str) -> set[int]:
    ordinals = ["first", "second", "third", "fourth"]
    found = {int(q) for q in re.findall(r"\bq([1-4])\b", text)}
    for name in re.findall(r"\b(first|second|third|fourth)[- ]quarter\b", text):
        found.add(ordinals.index(name) + 1)
    return found


def interpret(question: str, issuers: Sequence[Issuer], issuer_id: str | None = None) -> Interpretation:
    """Resolve a question against known issuers. Never guesses between two readings."""
    text = " ".join(question.lower().split())
    named = [i for i in issuers if is_named(i, question)]
    selected = next((i for i in issuers if issuer_id in (i.issuer_id, i.ticker)), None) if issuer_id else None
    if issuer_id and selected is None:
        return Interpretation(status="unsupported", message=f"No evidence is stored for {issuer_id}.")
    if selected and any(i != selected for i in named):
        other = next(i for i in named if i != selected)
        return Interpretation(
            status="clarify",
            message=f"The question names {other.name} but {selected.name} is selected.",
            options=[selected.name, other.name],
        )
    if selected is None and len(named) != 1:
        return Interpretation(
            status="clarify",
            message="Which issuer do you mean?" if not named else "The question names more than one issuer.",
            options=[i.name for i in (named or issuers)],
        )
    issuer = selected or named[0]

    metrics: list[Metric] = [m for m, pattern in _METRICS.items() if _has(pattern, text)]
    if len(metrics) > 1:
        return Interpretation(
            status="clarify",
            issuer=issuer,
            message="Ask about one margin at a time.",
            options=[m.replace("_", " ") for m in metrics],
        )
    if not metrics:
        return Interpretation(
            status="unsupported", issuer=issuer, message="Only operating margin and gross margin are supported."
        )
    if _has(_SEQUENTIAL, text):
        return Interpretation(
            status="unsupported",
            issuer=issuer,
            metric=metrics[0],
            message="Only year-over-year comparisons are supported. Seasonal quarters are not compared sequentially.",
        )

    text_without_ytd = re.sub(_YEAR_TO_DATE, " ", text)
    spans = [months for months, pattern in _PERIODS.items() if _has(pattern, text_without_ytd)]
    year_to_date = _has(_YEAR_TO_DATE, text)
    quarters = fiscal_quarters(text)
    if len(quarters) > 1:
        return Interpretation(
            status="clarify",
            issuer=issuer,
            metric=metrics[0],
            message="Which fiscal quarter do you mean?",
            options=[f"Q{i}" for i in sorted(quarters)],
        )
    quarter = next(iter(quarters), None)
    # "Q3 of fiscal year 2023" is a quarter, not a year.
    if quarter and 12 in spans:
        spans.remove(12)
    if len(spans) + year_to_date > 1:
        return Interpretation(
            status="clarify",
            issuer=issuer,
            metric=metrics[0],
            message="The question names more than one period length.",
            options=[f"{m} months" for m in spans] + (["year to date"] if year_to_date else []),
        )
    year = re.search(r"\b(?:fy ?)?(20\d\d)\b", text)
    return Interpretation(
        status="ok",
        issuer=issuer,
        metric=metrics[0],
        months=spans[0] if spans else None,
        year_to_date=year_to_date,
        fiscal_year=int(year.group(1)) if year else None,
        fiscal_quarter=quarter,
        wants_explanation=_has(_EXPLAIN, text),
    )
