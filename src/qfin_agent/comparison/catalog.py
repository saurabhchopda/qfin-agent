"""Read-only workspace inventory shared by the local HTTP and command interfaces."""

from datetime import date, datetime

from qfin_agent.comparison.entities import identifiers
from qfin_agent.comparison.service import ComparisonService
from qfin_agent.financials.contracts import Cell, Entity, Finding, Record
from qfin_agent.financials.metrics import NodeBuilder, compute
from qfin_agent.financials.panel import FinancialPanel
from qfin_agent.financials.registry import METRICS


class IssuerSummary(Record):
    issuer_id: str
    cik: int
    name: str
    fiscal_year_end: str
    latest_filing: date | None
    latest_quarter: date | None
    filing_count: int
    passage_count: int


class MetricCoverage(Record):
    issuer_id: str
    as_of: datetime
    cells: list[Cell]
    findings: list[Finding]
    unmapped_tags: list[str]


def lookup(service: ComparisonService, key: str) -> Entity:
    for e in service.store.entities():
        if key.upper() in identifiers(e):
            return e
    raise KeyError(key)


def issuers(service: ComparisonService, cutoff: datetime) -> list[IssuerSummary]:
    store = service.store
    watermark = store.watermark()
    items = []
    for e in store.entities(cutoff, watermark):
        filings = store.filings(e.cik, cutoff, watermark)
        periodic = [f.period_end for f in filings if f.form in {"10-Q", "10-K", "10-Q/A", "10-K/A"}]
        items.append(
            IssuerSummary(
                issuer_id=e.issuer_id,
                cik=e.cik,
                name=e.name,
                fiscal_year_end=e.fiscal_year_end,
                latest_filing=max((f.filed_on for f in filings), default=None),
                latest_quarter=max(periodic, default=None),
                filing_count=len(filings),
                passage_count=len(store.passages(e.cik, [f.accession for f in filings], cutoff, watermark)),
            )
        )
    return items


def coverage(service: ComparisonService, key: str, cutoff: datetime) -> MetricCoverage:
    entity = lookup(service, key)
    panel = FinancialPanel.load(service.store, entity, cutoff, service.concepts)
    end = max(panel.quarter_ends(), default=cutoff.date())
    graph = NodeBuilder()
    cells = [compute(spec, panel, "ttm", end, graph) for spec in METRICS.values()]
    return MetricCoverage(
        issuer_id=entity.issuer_id,
        as_of=cutoff,
        cells=cells,
        findings=panel.findings,
        unmapped_tags=service.store.unmapped_tags(entity.cik),
    )
