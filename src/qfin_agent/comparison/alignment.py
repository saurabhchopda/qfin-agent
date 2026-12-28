"""Pin a common endpoint before any metric is calculated."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Protocol

from qfin_agent.comparison.contracts import ComparisonIntent, ComparisonPlan, IssuerFailure, IssuerWindow, Window
from qfin_agent.financials.contracts import FilingRef, Gap

STALE_DAYS = 200
MAX_SKEW = 45


class Span(Protocol):
    @property
    def start(self) -> date: ...

    @property
    def end(self) -> date: ...


class PanelView(Protocol):
    def quarter_ends(self) -> list[date]: ...
    def filing_for(self, end: date) -> FilingRef | None: ...
    def window(self, concept: str, end: date, n: int) -> Sequence[Span] | Gap: ...


@dataclass(frozen=True)
class Alignment:
    windows: dict[str, IssuerWindow]
    failures: list[IssuerFailure]


@dataclass(frozen=True)
class Coverage:
    as_of: datetime
    watermark: int
    concepts_sha256: str


def align(panels: Mapping[str, PanelView], as_of: datetime, window: Window) -> Alignment:
    failures = []
    options = {}
    windows = {}

    def reject(key: str, code: str, detail: str) -> None:
        failures.append(IssuerFailure(issuer_id=key, code=code, detail=detail))

    for key, panel in sorted(panels.items()):
        ends = sorted(e for e in panel.quarter_ends() if e <= as_of.date())
        if not ends:
            reject(key, "NOT_IN_SOURCE", "No eligible quarter with revenue.")
            continue
        if (as_of.date() - ends[-1]).days > STALE_DAYS:
            reject(key, "STALE", "The latest revenue quarter is more than 200 days old.")
            continue
        if window.kind == "fiscal_year":
            ends = [e for e in ends if (ref := panel.filing_for(e)) and ref.form in {"10-K", "10-K/A"}]
        if ends:
            options[key] = ends
        else:
            reject(key, "NOT_IN_SOURCE", "No eligible fiscal year end.")
    if not options:
        return Alignment({}, failures)
    anchor = min(ends[-1] for ends in options.values())
    for key, ends in options.items():
        pick = min(ends, key=lambda e: (abs((e - anchor).days), e))
        skew = abs((pick - anchor).days)
        if skew > MAX_SKEW:
            reject(key, "INCOMPARABLE_PERIODS", f"No quarter ends within {MAX_SKEW} days of {anchor}.")
            continue
        spans = panels[key].window("revenue", pick, window.quarters)
        if isinstance(spans, Gap):
            reject(key, "BROKEN_SERIES", spans.detail)
            continue
        periods = sorted(spans, key=lambda s: s.end)
        windows[key] = IssuerWindow(
            issuer_id=key,
            quarter_ends=[s.end for s in periods],
            weeks=[((s.end - s.start).days + 4) // 7 for s in periods],
            skew_days=skew,
            newer_quarter_excluded=ends[-1] if pick < ends[-1] else None,
        )
    # Nearest neighbours can be on opposite sides of the anchor.
    if windows:
        earliest = min(w.quarter_ends[-1] for w in windows.values())
        for key, w in list(windows.items()):
            if (w.quarter_ends[-1] - earliest).days > MAX_SKEW:
                reject(key, "INCOMPARABLE_PERIODS", "Selected endpoints would be over 45 days apart.")
                del windows[key]
    return Alignment(windows, failures)


def plan(intent: ComparisonIntent, alignment: Alignment, coverage: Coverage) -> ComparisonPlan:
    metrics = list(dict.fromkeys([*intent.metrics, *(c.metric_id for c in intent.conditions)]))
    return ComparisonPlan(
        intent,
        coverage.as_of,
        alignment.windows,
        metrics,
        alignment.failures,
        coverage.watermark,
        coverage.concepts_sha256,
    )
