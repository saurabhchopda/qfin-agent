"""Check identities within filings. A later recast may reclassify individual costs."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from decimal import Decimal, localcontext

from qfin_agent.financials.contracts import FactRow, FilingRef, Finding
from qfin_agent.financials.edgar import PERIODIC, TRANSITION
from qfin_agent.financials.periods import (
    DAY,
    QUARTER,
    YEAR,
    Period,
    Quarter,
    Vintages,
    derived,
    observations,
    quarters,
    vintages,
)
from qfin_agent.financials.registry import ConceptMap


def _costs(values: dict[str, Decimal]) -> Decimal | None:
    if "total_costs" in values:
        return values["total_costs"]
    if "cost_of_revenue" not in values:
        return None
    lines = ["cost_of_revenue", "research_development", "pre_opening"]
    parts = ["selling_marketing", "general_administrative"]
    if all(line in values for line in parts) or "selling_general_administrative" not in values:
        lines.extend(parts)
    else:
        lines.append("selling_general_administrative")
    if not any(line in values for line in lines[1:]):
        return None
    return sum((values[line] for line in lines if line in values), Decimal())


def quality_checks(
    rows: Sequence[FactRow],
    filings: Sequence[FilingRef],
    concepts: ConceptMap,
    *,
    series: dict[str, Vintages] | None = None,
    blocked: set[str] | None = None,
) -> list[Finding]:
    """Run on one issuer, either at ingestion or after applying both clocks on read."""
    findings: list[Finding] = []
    releases = [f for f in filings if f.form == "8-K" and "2.02" in f.items]
    reports = [f for f in filings if f.form in PERIODIC]
    if releases:
        latest = max(releases, key=lambda f: f.available_at)
        if all(f.available_at < latest.available_at for f in reports):
            findings.append(
                Finding(
                    cik=latest.cik,
                    code="newer_release",
                    severity="info",
                    accession=latest.accession,
                    detail=f"New earnings release available {latest.available_at.isoformat()}.",
                )
            )
    for filing in filings:
        if filing.form in TRANSITION:
            findings.append(
                Finding(
                    cik=filing.cik,
                    code="transition",
                    severity="info",
                    accession=filing.accession,
                    detail="Transition period excluded from quarterly windows.",
                )
            )
    alternatives: dict[Period, list[FactRow]] = defaultdict(list)
    seen: dict[tuple[Period, str, str], Decimal] = {}
    for row in rows:
        period = row.accession, row.start, row.end
        identity = period, row.tag, row.unit
        if seen.setdefault(identity, row.value) != row.value:
            findings.append(
                Finding(
                    cik=row.cik,
                    code="value_conflict",
                    severity="warn",
                    accession=row.accession,
                    detail=f"{row.tag} {row.start} to {row.end} has conflicting values.",
                )
            )
        if row.unit == "USD" and row.tag in concepts.concepts["revenue"].tags:
            alternatives[period].append(row)
    previous: dict[tuple[str, date | None, date], Decimal] = {}
    groups = observations(sorted(rows, key=lambda r: (r.available_at, r.accession)), concepts)
    for period, group in groups.items():
        accession, start, end = period
        cik = next(iter(group.values()))[0].cik
        span = f"{start} to {end}"
        values = {k: v[0].value for k, v in group.items() if len(v) == 1}
        for key, value in values.items():
            identity_key = key, start, end
            if identity_key in previous and previous[identity_key] != value:
                findings.append(
                    Finding(
                        cik=cik,
                        code="restated",
                        severity="info",
                        accession=accession,
                        detail=f"{key} {span} changed from {previous[identity_key]} to {value}.",
                    )
                )
            previous[identity_key] = value
        if not start:
            continue
        with localcontext() as ctx:
            ctx.prec = 40
            costs = _costs(values)
            if (
                "revenue" in values
                and "cost_of_revenue" in values
                and "gross_profit" in values
                and (values["gross_profit"] != values["revenue"] - values["cost_of_revenue"])
            ):
                findings.append(
                    Finding(
                        cik=cik,
                        code="gross_definition",
                        severity="info",
                        accession=accession,
                        detail=f"{span} reported gross profit differs from revenue less cost of revenue.",
                    )
                )
            if costs is None or "revenue" not in values or "operating_income" not in values:
                findings.append(
                    Finding(
                        cik=cik,
                        code="not_testable",
                        severity="info",
                        accession=accession,
                        detail=f"{span} insufficient inputs for the operating income identity.",
                    )
                )
                continue
            implied = costs + values["operating_income"]
            if remainder := values["revenue"] - implied:
                other = next((r for r in alternatives[period] if r.value == implied), None)
                if other and blocked is not None:
                    blocked.add(group["revenue"][0].fact_id)
                findings.append(
                    Finding(
                        cik=cik,
                        code="revenue_definition" if other else "unmapped_item",
                        severity="block" if other else "info",
                        accession=accession,
                        detail=f"{span} operating income remainder USD {remainder}."
                        + (f" Identity closes with {other.tag}." if other else ""),
                    )
                )
    if rows:
        findings.extend(period_checks(rows[0].cik, series or vintages(rows, concepts)))
    return findings


def rounding_unit(*values: Decimal) -> Decimal:
    unit = Decimal(1_000_000)
    with localcontext(prec=40):
        while unit > 1 and any(x % unit for x in values):
            unit /= 10
    return unit


def period_checks(cik: int, series: dict[str, Vintages]) -> list[Finding]:
    findings = []
    for key, v in series.items():
        for (start, end), items in v.spans.items():
            if not start:
                continue
            days = (end - start).days + 1
            if days not in QUARTER and days not in YEAR and not (154 <= days <= 303):
                findings.append(
                    Finding(
                        cik=cik,
                        code="span_unclassified",
                        severity="warn",
                        accession=items[-1].row.accession,
                        detail=f"{key} {start} to {end} spans {days} days.",
                    )
                )
        qs = quarters(v)
        previous = None
        for end in sorted(qs):
            q = qs[end]
            if not isinstance(q, Quarter):
                continue
            if previous and q.start != previous + DAY:
                findings.append(
                    Finding(
                        cik=cik,
                        code="series_gap",
                        severity="info",
                        accession=q.facts[0].accession,
                        detail=f"{key} discontinuity between {previous} and {q.start}.",
                    )
                )
            previous = end
        for end, candidate in derived(v).items():
            reported = qs[end]
            if not isinstance(reported, Quarter) or reported.derived or not isinstance(candidate, Quarter):
                continue
            annual, part = candidate.facts
            if not annual.start or (end - annual.start).days + 1 not in YEAR:
                continue
            tolerance = 2 * rounding_unit(reported.value, annual.value, part.value)
            if abs(candidate.value - reported.value) > tolerance:
                findings.append(
                    Finding(
                        cik=cik,
                        code="q4_agreement",
                        severity="warn",
                        accession=reported.facts[0].accession,
                        detail=f"{key} {end} reported {reported.value}, derived {candidate.value}.",
                    )
                )
    return findings
