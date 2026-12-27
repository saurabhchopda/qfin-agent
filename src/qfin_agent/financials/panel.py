"""One issuer at one public cutoff and ingest watermark. Reads below load are pure."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal, localcontext

from qfin_agent.financials.contracts import Entity, FactRow, FilingRef, Gap
from qfin_agent.financials.edgar import PERIODIC
from qfin_agent.financials.periods import DAY, Instant, Quarter, Trailing, conflict, quarters, roll_forward, vintages
from qfin_agent.financials.quality import quality_checks
from qfin_agent.financials.registry import ConceptMap
from qfin_agent.financials.store import FinancialStore


class FinancialPanel:
    def __init__(
        self, entity: Entity, as_of: datetime, concepts: ConceptMap, rows: list[FactRow], filings: list[FilingRef]
    ):
        self.entity, self.as_of, self.concepts = entity, as_of, concepts
        self.rows = [r for r in rows if r.cik == entity.cik and r.available_at <= as_of]
        self.filings = [f for f in filings if f.cik == entity.cik and f.available_at <= as_of]
        self.series = vintages(self.rows, concepts)
        self._quarters = {key: quarters(v) for key, v in self.series.items()}
        self._blocked: set[str] = set()
        self.findings = quality_checks(self.rows, self.filings, concepts, series=self.series, blocked=self._blocked)
        self.restated_ids = {
            item.row.fact_id
            for series in self.series.values()
            for versions in series.spans.values()
            if len({v.row.value for v in versions}) > 1
            for item in versions
        }

    @classmethod
    def load(
        cls, store: FinancialStore, entity: Entity, as_of: datetime, concepts: ConceptMap, watermark: int | None = None
    ) -> FinancialPanel:
        limit = store.watermark() if watermark is None else watermark
        return cls(
            entity,
            as_of,
            concepts,
            store.panel_rows(entity.cik, concepts.tags(), as_of, limit),
            store.filings(entity.cik, as_of, limit),
        )

    def _missing(self, concept: str, end: date) -> Gap:
        spec = self.concepts.concepts.get(concept)
        if spec and not self.series[concept].spans and not any(r.tag in spec.tags for r in self.rows):
            return Gap(code="NOT_REPORTED", concept=concept, period_end=end, detail="No eligible reports of this line.")
        return Gap(
            code="NOT_IN_SOURCE", concept=concept, period_end=end, detail="No eligible USD amount for this period."
        )

    def _definition(self, concept: str, end: date) -> Gap:
        return Gap(
            code="REVENUE_DEFINITION",
            concept=concept,
            period_end=end,
            detail="Operating income reconciles only with another revenue tag in the filing.",
        )

    def quarter(self, concept: str, end: date) -> Quarter | Gap:
        q = self._quarters.get(concept, {}).get(end)
        if q is None:
            return self._missing(concept, end)
        if isinstance(q, Quarter):
            if any(r.fact_id in self._blocked for r in q.facts):
                return self._definition(concept, end)
            if self.concepts.concepts[concept].optional:
                income = self._quarters["operating_income"].get(end)
                if not isinstance(income, Quarter) or [r.accession for r in income.facts] != [
                    r.accession for r in q.facts
                ]:
                    return self._missing(concept, end)
        return q

    def window(self, concept: str, end: date, n: int) -> list[Quarter] | Gap:
        """Return chronological quarters. Do not hop over holes or overlaps."""
        result: list[Quarter] = []
        cursor = end
        for _ in range(n):
            q = self.quarter(concept, cursor)
            if isinstance(q, Gap):
                if result and q.code == "NOT_IN_SOURCE":
                    return Gap(
                        code="BROKEN_SERIES",
                        concept=concept,
                        period_end=cursor,
                        detail=f"Expected an adjacent quarter ending {cursor}.",
                    )
                return q
            result.append(q)
            cursor = q.start - DAY
        return result[::-1]

    def trailing(self, concept: str, end: date) -> Trailing | Gap:
        window = self.window(concept, end, 4)
        if isinstance(window, Gap):
            if window.code not in {"BROKEN_SERIES", "NOT_IN_SOURCE", "NO_COMMON_VINTAGE"}:
                return window
            series = self.series.get(concept)
            if not series or self.concepts.concepts[concept].optional:
                return window
            fallback = roll_forward(series, end)
            if fallback and any(r.fact_id in self._blocked for r in fallback.facts):
                return self._definition(concept, end)
            return fallback or window
        with localcontext(prec=40):
            value = sum((q.value for q in window), Decimal())
        return Trailing(window[0].start, end, value, tuple(window), tuple(r for q in window for r in q.facts))

    def instant(self, concept: str, on: date) -> Instant | Gap:
        series = self.series.get(concept)
        if not series or not (items := series.spans.get((None, on))):
            return self._missing(concept, on)
        item = items[-1]
        if item.conflict:
            return conflict(concept, on)
        return Instant(on, item.row.value, item.row)

    def quarter_ends(self) -> list[date]:
        return sorted(end for end in self._quarters["revenue"] if isinstance(self.quarter("revenue", end), Quarter))

    def filing_for(self, end: date) -> FilingRef | None:
        return max(
            (f for f in self.filings if f.period_end == end and f.form in PERIODIC),
            key=lambda f: (f.available_at, f.accession),
            default=None,
        )
