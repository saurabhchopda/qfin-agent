"""Check identities within filings. A later recast may reclassify individual costs."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from decimal import Decimal, localcontext

from qfin_agent.financials.contracts import FactRow, FilingRef, Finding
from qfin_agent.financials.edgar import PERIODIC, TRANSITION
from qfin_agent.financials.registry import ConceptMap

Period = tuple[str, date | None, date]


def observations(rows: Sequence[FactRow], concepts: ConceptMap) -> dict[Period, dict[str, list[FactRow]]]:
    """Keep all values of the selected tag, so a conflict cannot be hidden by a fallback."""
    groups: dict[Period, dict[str, list[FactRow]]] = defaultdict(dict)
    tags = {tag: (key, i) for key, spec in concepts.concepts.items() for i, tag in enumerate(spec.tags)}
    for row in rows:
        if row.unit != "USD" or row.tag not in tags or row.form not in PERIODIC:
            continue
        key, priority = tags[row.tag]
        group = groups[row.accession, row.start, row.end]
        items = group.get(key, [])
        if not items or priority < tags[items[0].tag][1]:
            group[key] = [row]
        elif row.tag == items[0].tag and all(old.value != row.value for old in items):
            items.append(row)
    return groups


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


def quality_checks(rows: Sequence[FactRow], filings: Sequence[FilingRef], concepts: ConceptMap) -> list[Finding]:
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
            series = key, start, end
            if series in previous and previous[series] != value:
                findings.append(
                    Finding(
                        cik=cik,
                        code="restated",
                        severity="info",
                        accession=accession,
                        detail=f"{key} {span} changed from {previous[series]} to {value}.",
                    )
                )
            previous[series] = value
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
    return findings
