"""Independent replay of a draft against the public and ingest clocks."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import TYPE_CHECKING, get_args
from urllib.parse import quote

from qfin_agent.comparison.contracts import (
    CheckName,
    CheckResult,
    Claim,
    ComparisonObjection,
    ComparisonPlan,
    CostBridge,
    Draft,
    Ranking,
    Verification,
)
from qfin_agent.comparison.ranking import conclude, define
from qfin_agent.financials.contracts import Basis, Cell, FactRow, FilingRef, Node, fact_id, node_id
from qfin_agent.financials.registry import METRICS, ROOT, ConceptMap, load_concepts, load_glossary

if TYPE_CHECKING:
    from qfin_agent.financials.store import FinancialStore

_DAY = timedelta(days=1)
_ZERO = Decimal(0)
_FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A"}
_FLAGS = {
    "EXTRA_WEEK",
    "five_point",
    "mixed_vintage",
    "reported_gross_profit",
    "restated",
    "single_route",
    "two_point",
}


class _Invalid(ValueError):
    """Evidence or calculation inconsistent with the requested measure."""


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise _Invalid(reason)


def _rounding(values: list[Decimal]) -> Decimal:
    unit = Decimal(1_000_000)
    while unit > 1 and any(value % unit for value in values):
        unit /= 10
    return unit


def _pair(long: list[FactRow], short: list[FactRow]) -> tuple[FactRow, FactRow] | None:
    """Find the most recent subtraction with a short leg on the same accounting basis."""
    for index in reversed(range(len(long))):
        top = long[index]
        bottom = next((s for s in reversed(short) if s.available_at <= top.available_at), None)
        if bottom is None:
            continue
        if index:
            previous = long[index - 1]
            if previous.value != top.value and bottom.available_at <= previous.available_at:
                continue
        return top, bottom
    return None


class _Ledger:
    """Index one issuer's eligible observations by filing, then by economic period."""

    def __init__(self, rows: list[FactRow], concepts: ConceptMap):
        self.by_id = {r.fact_id: r for r in rows}
        self.filing: dict[tuple[str, date | None, date], dict[str, FactRow]] = defaultdict(dict)
        self.series: dict[tuple[str, date | None, date], list[FactRow]] = defaultdict(list)
        self.starts: dict[tuple[str, date], set[date]] = defaultdict(set)
        self.ends: dict[tuple[str, date], set[date]] = defaultdict(set)
        self.alternate: dict[str, list[Decimal]] = {}
        self.conflicts: set[str] = set()
        tags = {tag: (key, i) for key, spec in concepts.concepts.items() for i, tag in enumerate(spec.tags)}
        # panel_rows is ordered by end, release time and accession. Keep that order
        # when selecting the highest priority tag in each filing.
        for r in rows:
            if r.form not in _FORMS or r.unit != "USD":
                continue
            key, priority = tags[r.tag]
            group = self.filing[r.accession, r.start, r.end]
            old = group.get(key)
            if old and old.tag == r.tag and old.value != r.value:
                self.conflicts.add(old.fact_id)
            if old is None or priority < tags[old.tag][1]:
                group[key] = r
        for (_, start, end), group in self.filing.items():
            for key, row in group.items():
                self.series[key, start, end].append(row)
                if start:
                    self.starts[key, end].add(start)
                    self.ends[key, start].add(end)
        for r in rows:
            if r.tag in concepts.concepts["revenue"].tags and r.unit == "USD" and r.form in _FORMS:
                selected = self.filing[r.accession, r.start, r.end]["revenue"]
                if selected.tag != r.tag:
                    self.alternate.setdefault(selected.fact_id, []).append(r.value)

    def quarter(self, key: str, end: date) -> tuple[date, tuple[FactRow, ...]]:
        starts = sorted(self.starts[key, end], reverse=True)
        for start in starts:
            if 77 <= (end - start).days + 1 <= 120:
                return start, (self.series[key, start, end][-1],)
        for start in starts:
            for cutoff in sorted(self.ends[key, start], reverse=True):
                if 77 <= (end - cutoff).days <= 120:
                    pair = _pair(self.series[key, start, end], self.series[key, start, cutoff])
                    if pair:
                        return cutoff + _DAY, pair
        raise _Invalid(f"No eligible quarter for {key} ending {end}.")

    def latest_revenue_quarter(self, cutoff: date) -> date:
        ends = sorted((end for key, end in self.starts if key == "revenue" and end <= cutoff), reverse=True)
        for end in ends:
            try:
                _, facts = self.quarter("revenue", end)
            except _Invalid:
                continue
            if all(r.fact_id not in self.conflicts for r in facts):
                return end
        raise _Invalid("No usable revenue quarter.")

    def annual_ends(self, cutoff: date) -> set[date]:
        return {
            end
            for (key, start, end), rows in self.series.items()
            if key == "revenue"
            and start
            and 350 <= (end - start).days + 1 <= 380
            and end <= cutoff
            and any(r.form in {"10-K", "10-K/A"} for r in rows)
        }

    def roll(self, key: str, start: date, end: date) -> tuple[FactRow, ...]:
        """Return FY alone at year end, otherwise FY minus prior YTD plus current YTD."""
        if annual := self.series[key, start, end]:
            return (annual[-1],)
        for ytd_start in sorted(self.starts[key, end]):
            fy_end = ytd_start - _DAY
            for fy_start in sorted(self.starts[key, fy_end]):
                if not 350 <= (ytd_start - fy_start).days <= 380:
                    continue
                prior = self.series[key, fy_start, start - _DAY]
                pair = _pair(self.series[key, fy_start, fy_end], prior)
                if pair:
                    return *pair, self.series[key, ytd_start, end][-1]
        return ()

    def identity(self, revenue: FactRow) -> Decimal | None:
        same = self.filing[revenue.accession, revenue.start, revenue.end]
        if "operating_income" not in same:
            return None
        if "total_costs" in same:
            lines = ["total_costs"]
        elif "cost_of_revenue" in same:
            lines = ["cost_of_revenue", "research_development", "pre_opening"]
            parts = ["selling_marketing", "general_administrative"]
            if "selling_general_administrative" in same and not all(k in same for k in parts):
                lines.append("selling_general_administrative")
            else:
                lines.extend(parts)
        else:
            return None
        values = [same[k].value for k in [*lines, "operating_income"] if k in same]
        expected = sum(values, _ZERO)
        delta = revenue.value - expected
        if abs(delta) > _rounding([*values, revenue.value]):
            for other in self.alternate.get(revenue.fact_id, []):
                if abs(other - expected) <= _rounding([*values, other]):
                    raise _Invalid(f"revenue_definition in {revenue.accession} for {revenue.end}.")
        return delta


def _calculate(node: Node, args: list[Node]) -> Decimal:
    _require(bool(args), "Calculation has no operands.")
    values = [arg.value for arg in args]
    if node.op in ("sum", "average", "subtract", "scale"):
        _require(all(arg.unit == node.unit for arg in args), "Incompatible operand units.")
    if node.op == "sum":
        return sum(values, _ZERO)
    if node.op == "average":
        return sum(values, _ZERO) / len(values)
    if node.op == "scale" and node.start and len(values) == 1:
        weeks = round(Decimal((node.end - node.start).days + 1) / 7)
        _require(weeks > 0, "Invalid number of weeks.")
        return values[0] / weeks
    _require(len(args) == 2 and args[0].unit == args[1].unit, "Expected two comparable values.")
    a, b = values
    if node.op == "subtract":
        return a - b
    if node.op == "change_bps" and node.unit == "bps":
        return (a - b) * 10_000
    if node.op in ("divide", "growth") and node.unit in ("fraction", "times"):
        _require(b > 0, "Non-positive denominator.")
        return a / b - int(node.op == "growth")
    raise _Invalid("Unexpected calculation or unit.")


def _url(ref: FilingRef) -> str:
    folder = f"https://www.sec.gov/Archives/edgar/data/{ref.cik}/{ref.accession.replace('-', '')}/"
    return folder + quote(ref.primary_document or f"{ref.accession}-index.html", safe="")


def _weekly_roots(cell: Cell) -> list[str]:
    return [f.removeprefix("per_week_growth:") for f in cell.flags if f.startswith("per_week_growth:")]


class _Replay:
    def __init__(self, draft: Draft, plan: ComparisonPlan, store: FinancialStore, concepts: ConceptMap):
        self.draft = draft
        self.plan = plan
        self.store = store
        self.ciks = {e.issuer_id: e.cik for e in store.entities(plan.as_of, plan.watermark)}
        self.books = {
            issuer: _Ledger(store.panel_rows(cik, concepts.tags(), plan.as_of, plan.watermark), concepts)
            for issuer, cik in self.ciks.items()
            if issuer in plan.windows
        }
        self.rows = store.facts_by_id(set(draft.facts) | {n.fact_id for n in draft.nodes.values() if n.fact_id})
        self.refs = {
            f.accession: f
            for issuer in self.books
            for f in store.filings(self.ciks[issuer], plan.as_of, plan.watermark)
        }
        self.concepts = concepts
        self.checked: dict[str, frozenset[str]] = {}
        self.problems: dict[tuple[CheckName, str], str] = {}
        self.skipped: dict[CheckName, set[str]] = defaultdict(set)
        self.tested_identity = False
        self.tested_roll = False
        self.notes: set[str] = set()
        self.cells = {c.cell_id: c for c in draft.cells}

    def fail(self, check: CheckName, subject: str, reason: str) -> None:
        self.problems.setdefault((check, subject), reason)

    def result(self) -> Verification:
        objections = [ComparisonObjection(s, c, reason) for (c, s), reason in self.problems.items()]
        checks = []
        for name in get_args(CheckName):
            bad = [o for o in objections if o.check == name]
            if bad:
                checks.append(
                    CheckResult(
                        check=name,
                        status="fail",
                        subject_ids=[o.subject for o in bad],
                        detail=" ".join(dict.fromkeys(o.requirement for o in bad)),
                    )
                )
            elif name in self.skipped:
                detail = (
                    "single_route: independent trailing comparison unavailable."
                    if name == "roll_forward"
                    else "No testable inputs."
                )
                checks.append(
                    CheckResult(check=name, status="not_run", subject_ids=sorted(self.skipped[name]), detail=detail)
                )
            else:
                detail = " ".join(sorted(self.notes)) if name == "identity" and self.notes else "Verified."
                checks.append(CheckResult(check=name, status="pass", subject_ids=[], detail=detail))
        return Verification(checks, objections)

    def eligible(self) -> None:
        cutoff = self.plan.as_of
        timestamps = [f.available_at for f in self.draft.facts.values()]
        timestamps.extend(p.available_at for p in self.draft.passages.values())
        timestamps.extend(r.available_at for r in self.rows.values())
        if any(t > cutoff for t in timestamps):
            self.fail("eligible", "LEAKAGE", "Evidence became public after the cutoff.")
        eligible = {key for book in self.books.values() for key in book.by_id}
        if self.rows.keys() != self.draft.facts.keys() or self.rows.keys() - eligible:
            self.fail("eligible", "LEAKAGE", "Evidence outside the eligible snapshot.")

        self.passage_sources()
        self.unlinked()

    def passage_sources(self) -> None:
        """Check the cards that no active claim will check. Withdrawn quotes stay in the record."""
        active = {
            key
            for claim in self.draft.claims
            if claim.kind == "commentary" and claim.status != "withdrawn"
            for key in claim.passage_ids
        }
        for key, card in self.draft.passages.items():
            if key in active:
                continue
            cik = self.ciks.get(card.issuer_id, 0)
            args = self.plan.as_of, self.plan.watermark
            source = {p.passage_id: p for p in self.store.passages(cik, [card.accession], *args)}.get(key)
            ref = {f.accession: f for f in self.store.filings(cik, *args)}.get(card.accession)
            if (
                not source
                or not ref
                or card.passage_id != key
                or source.headings != card.headings
                or card.text not in source.text
                or (card.form, card.available_at, card.period_end) != (ref.form, ref.available_at, ref.period_end)
                or card.url != _url(ref)
            ):
                self.fail("eligible", "LEAKAGE", "Passage differs from the eligible snapshot.")

    def unlinked(self) -> None:
        """Reject anything the replay below will not reach. It would be published without a check."""
        available = [c for c in self.draft.cells if c.status == "available"]
        pending = [c.node_id for c in available if c.node_id]
        pending.extend(key for cell in available for key in _weekly_roots(cell))
        for bridge in self.draft.bridges:
            pending.extend(k for k in (bridge.total_node_id, bridge.other_node_id) if k)
            pending.extend(row.node_id for row in bridge.rows)
        reached: set[str] = set()
        facts: set[str] = set()
        while pending:
            key = pending.pop()
            if key in reached or key not in self.draft.nodes:
                continue
            reached.add(key)
            node = self.draft.nodes[key]
            pending.extend(node.inputs)
            if node.op == "fact" and node.fact_id:
                facts.add(node.fact_id)
        cited = {key for claim in self.draft.claims for key in claim.passage_ids}
        extra = (self.draft.nodes.keys() - reached) | (self.draft.facts.keys() - facts)
        for key in sorted(extra | (self.draft.passages.keys() - cited)):
            self.fail("lineage", key, "Evidence is not linked to a published value or quote.")

    def leaf(self, node: Node) -> str:
        key = node.fact_id or ""
        card, row = self.draft.facts[key], self.rows[key]
        book = self.books[card.issuer_id]
        _require(
            key in book.by_id and key not in book.conflicts and row.form in _FORMS, "Unavailable or conflicting fact."
        )
        _require(
            not node.inputs
            and (node.value, node.unit, node.start, node.end) == (row.value, row.unit, row.start, row.end),
            "Fact leaf differs from source.",
        )
        _require(
            key == fact_id(row.accession, row.tag, row.unit, row.start, row.end, row.value)
            and row.tag in self.concepts.concepts[card.concept].tags
            and all(getattr(row, attr) == getattr(card, attr) for attr in FactRow.model_fields if attr != "cik"),
            "Fact card differs from source.",
        )
        _require(
            row.accession in self.refs and card.url == _url(self.refs[row.accession]), "Link differs from the filing."
        )
        return key

    def replay(self, key: str, path: tuple[str, ...] = ()) -> frozenset[str]:
        if key in self.checked:
            return self.checked[key]
        _require(key not in path and len(path) < 100, "Cyclic or excessively deep lineage.")
        n = self.draft.nodes[key]
        _require(
            key == n.node_id == node_id(n.op, n.inputs, n.value, n.unit, n.start, n.end, n.fact_id),
            "Node identifier mismatch.",
        )
        if n.op == "fact":
            leaves = frozenset([self.leaf(n)])
        else:
            leaves = frozenset(f for parent in n.inputs for f in self.replay(parent, (*path, key)))
            _require(n.fact_id is None and _calculate(n, self.args(n)) == n.value, "Calculation does not replay.")
        self.checked[key] = leaves
        return leaves

    def args(self, n: Node) -> list[Node]:
        return [self.draft.nodes[k] for k in n.inputs]

    def flow(self, book: _Ledger, key: str, n: Node, end: date, count: int, subject: str) -> None:
        if n.start is None or n.end != end or n.unit != "USD":
            raise _Invalid("Wrong flow period or unit.")
        if count == 1:
            start, facts = book.quarter(key, end)
            _require(start == n.start, "Quarter start differs from the source.")
            ids = [n.fact_id] if n.op == "fact" else [a.fact_id for a in self.args(n)]
            _require(
                n.op in ("fact", "subtract") and ids == [r.fact_id for r in facts],
                f"Wrong tag, period or vintage for {key} ending {end}.",
            )
            return

        _require(350 <= (end - n.start).days + 1 <= 380, "Expected a trailing year.")
        self.tested_roll = True
        route = book.roll(key, n.start, end)
        args = self.args(n)
        if n.op != "sum" or len(args) != 4:
            _require(
                bool(route) and self.replay(n.node_id) == {r.fact_id for r in route} and n.value == _rolled(route),
                "Invalid single-route amount.",
            )
            self.skipped["roll_forward"].add(subject)
            return
        cursor = end
        for arg in sorted(args, key=lambda a: a.end, reverse=True):
            self.flow(book, key, arg, cursor, 1, subject)
            cursor = (arg.start or cursor) - _DAY
        _require(cursor + _DAY == n.start, "Noncontiguous quarters.")
        if not route or any(r.fact_id in book.conflicts for r in route):
            self.skipped["roll_forward"].add(subject)
        elif abs(n.value - _rolled(route)) > 4 * _rounding([r.value for r in route] + [arg.value for arg in args]):
            self.fail("roll_forward", subject, f"{key} ending {end} disagrees with the annual roll-forward.")

    def level(self, book: _Ledger, metric: str, node: Node, end: date, count: int, subject: str) -> None:
        spec = METRICS[metric]
        _require(node.end == end and node.unit == spec.unit, "Wrong metric period or unit.")
        _require(node.op != "scale", "A per-week amount is only a sensitivity.")

        def flow(key: str, amount: Node) -> None:
            _require(amount.start == node.start, "Mismatched flow periods.")
            self.flow(book, key, amount, end, count, subject)

        def balance(key: str, instant: Node, when: date) -> None:
            rows = book.series[key, None, when]
            _require(bool(rows) and instant.fact_id == rows[-1].fact_id, f"Incorrect {key} balance.")

        if metric in ("revenue", "capital_expenditure", "operating_cash_flow"):
            flow(metric, node)
            return
        numerator = node
        if spec.unit != "USD":
            _require(node.op == "divide", "Expected a ratio.")
            numerator, denominator = self.args(node)
            if metric == "current_ratio":
                _require(node.start is None, "Expected a balance sheet instant.")
                balance("current_assets", numerator, end)
                balance("current_liabilities", denominator, end)
                return
            if metric == "inventory_turnover":
                count = 4
                flow("cost_of_revenue", numerator)
                dates = sorted(a.end for a in self.args(numerator))
                balances = self.args(denominator)
                _require(denominator.op == "average" and len(balances) in (2, 5), "Incorrect inventory average.")
                expected = [(node.start or end) - _DAY, *(dates if len(balances) == 5 else [end])]
                for when, instant in zip(expected, sorted(balances, key=lambda a: a.end), strict=True):
                    balance("inventory", instant, when)
                return
            if metric == "operating_working_capital":
                count = 4
            flow("revenue" if metric == "gross_margin" else spec.inputs[-1], denominator)
        if metric in ("free_cash_flow", "free_cash_flow_margin", "gross_margin", "operating_working_capital"):
            if metric == "gross_margin" and numerator.op != "subtract":
                flow("gross_profit", numerator)
                return
            _require(numerator.op == "subtract", "Expected a difference.")
            left, right = self.args(numerator)
            if metric == "operating_working_capital":
                _require(left.op == "sum", "Expected receivables plus inventory.")
                receivables, inventory = self.args(left)
                balance("receivables", receivables, end)
                balance("inventory", inventory, end)
                balance("payables", right, end)
            else:
                flow(spec.inputs[0], left)
                flow(spec.inputs[1], right)
        else:
            flow(spec.inputs[0], numerator)

    def cell(self, c: Cell) -> None:
        _require(self.concepts.sha256 == self.plan.concepts_sha256, "Concept map differs from the plan.")
        issuer, metric, basis = c.issuer_id, c.metric_id, c.basis
        ends = self.plan.windows[issuer].quarter_ends
        book = self.books[issuer]
        last = ends[-1]
        key = c.node_id or ""
        leaves = self.replay(key)
        node = self.draft.nodes[key]
        _require(
            c.cell_id == f"{issuer}.{metric}.{basis}.{c.end}"
            and (node.value, node.unit, node.start, node.end) == (c.value, c.unit, c.start, c.end),
            "Cell differs from its root.",
        )
        _require(all(self.draft.facts[f].issuer_id == issuer for f in leaves), "Wrong issuer.")
        if basis in ("quarter", "yoy", "instant"):
            _require(c.end in ends, "Quarter outside the requested window.")
        elif basis == "ttm_prior":
            _require(c.end == self.prior(book, last), "Wrong prior year.")
        else:
            _require(c.end == last, "Wrong window end.")
        count = 4 if basis in ("ttm", "ttm_prior", "change") else 1
        if basis in ("change", "yoy", "endpoint"):
            prior_end = ends[0] if basis == "endpoint" else self.prior(book, c.end)
            _require(
                node.op == ("growth" if METRICS[metric].unit == "USD" else "change_bps"), "Incorrect change formula."
            )
            now, prior = self.args(node)
            _require(now.op != "scale" and prior.op != "scale", "Reported change must use unadjusted amounts.")
            _require(node.start == (prior.start or prior.end), "Wrong change start.")
            self.level(book, metric, now, c.end, count, c.cell_id)
            self.level(book, metric, prior, prior_end, count, c.cell_id)
        else:
            self.level(book, metric, node, c.end, count, c.cell_id)
        weekly = _weekly_roots(c)
        if weekly:
            _require(len(weekly) == 1 and node.op == "growth", "Invalid per-week growth reference.")
            self.replay(weekly[0])
            growth = self.draft.nodes[weekly[0]]
            _require(
                (growth.op, growth.unit, growth.start, growth.end) == ("growth", "fraction", node.start, node.end),
                "Incorrect per-week growth period or unit.",
            )
            for adjusted, raw in zip(self.args(growth), self.args(node), strict=True):
                _require(
                    adjusted.op == "scale"
                    and adjusted.inputs == [raw.node_id]
                    and (adjusted.start, adjusted.end) == (raw.start, raw.end),
                    "Per-week growth must scale both reported periods.",
                )
        for f in sorted(leaves):
            if self.draft.facts[f].concept == "revenue":
                try:
                    row = self.rows[f]
                    delta = book.identity(row)
                    if delta is not None:
                        self.tested_identity = True
                        if delta:
                            self.notes.add(f"{row.accession} {row.start} to {row.end}: unmapped_item USD {delta}.")
                except _Invalid as error:
                    self.fail("identity", c.cell_id, str(error))

    @staticmethod
    def prior(book: _Ledger, end: date) -> date:
        for _ in range(4):
            end = book.quarter("revenue", end)[0] - _DAY
        return end

    def alignment(self) -> None:
        last = {k: w.quarter_ends[-1] for k, w in self.plan.windows.items() if w.quarter_ends}
        latest = list(last.values())
        annual = self.annual_ends() if self.plan.intent.window.kind == "fiscal_year" else {}
        # In a fiscal comparison the slowest company sets the common year. It can itself be excluded.
        anchor = min((max(ends) for ends in annual.values()), default=self.plan.as_of.date())
        for issuer, w in self.plan.windows.items():
            ends = w.quarter_ends
            try:
                _require(
                    w.issuer_id == issuer and len(ends) == len(w.weeks) == self.plan.intent.window.quarters,
                    "Incorrect window length.",
                )
                cutoff = self.plan.as_of.date()
                fresh_end = self.books[issuer].latest_revenue_quarter(cutoff)
                _require(
                    ends[-1] <= fresh_end and (cutoff - fresh_end).days <= 200 and (ends[-1] - min(latest)).days <= 45,
                    "Stale or incomparable quarter end.",
                )
                if self.plan.intent.window.kind == "fiscal_year":
                    newest = annual[issuer]
                    _require(
                        ends[-1] == min(newest, key=lambda e: (abs((e - anchor).days), e))
                        and (ends[-1] == max(newest) or w.newer_quarter_excluded == max(newest)),
                        "Wrong fiscal year end.",
                    )
                else:
                    _require((cutoff - ends[-1]).days <= 200, "Stale selected window.")
                for index, end in enumerate(ends):
                    start, _ = self.books[issuer].quarter("revenue", end)
                    _require(
                        (not index or start == ends[index - 1] + _DAY)
                        and w.weeks[index] == round(Decimal((end - start).days + 1) / 7),
                        "Broken quarterly series.",
                    )
            except (KeyError, _Invalid) as error:
                self.fail("alignment", issuer, str(error))

    def annual_ends(self) -> dict[str, set[date]]:
        """Return the fiscal year ends of every requested company with recent figures."""
        cutoff = self.plan.as_of.date()
        found = {}
        for issuer in self.plan.intent.issuers:
            book = self.books.get(issuer)
            if book is None:
                rows = self.store.panel_rows(
                    self.ciks[issuer], self.concepts.tags(), self.plan.as_of, self.plan.watermark
                )
                book = _Ledger(rows, self.concepts)
            try:
                recent = (cutoff - book.latest_revenue_quarter(cutoff)).days <= 200
            except _Invalid:
                continue
            ends = book.annual_ends(cutoff)
            if recent and ends:
                found[issuer] = ends
        return found

    def flags(self, c: Cell) -> None:
        extra = {f for f in c.flags if not f.startswith("per_week_growth:")}
        _require(extra <= _FLAGS, "Unknown flag.")
        points = set()
        pending = [c.node_id] if c.node_id else []
        while pending:
            node = self.draft.nodes[pending.pop()]
            pending.extend(node.inputs)
            if node.op == "average":
                points.add("two_point" if len(node.inputs) == 2 else "five_point")
        _require(points == extra & {"two_point", "five_point"}, "Average differs from its flag.")

    def bridge(self, b: CostBridge) -> None:
        key = b.total_node_id or ""
        self.replay(key)
        total = self.draft.nodes[key]
        _require(
            total.op == "change_bps" and total.value == b.total_bps and b.complete == (abs(b.other_bps) <= 5),
            "Bridge total or completeness differs.",
        )
        now, prior = self.args(total)
        issuer = b.subject
        current = self.plan.windows[issuer].quarter_ends[-1]
        count = 4
        if b.kind == "over_time":
            _require(b.baseline == "ttm_prior", "Invalid baseline.")
            baseline, previous = issuer, self.prior(self.books[issuer], current)
        else:
            baseline, previous = b.baseline, self.plan.windows[b.baseline].quarter_ends[-1]
            if self.plan.intent.window.kind == "latest_quarter":
                count = 1
        for company, end, margin in [(issuer, current, now), (baseline, previous, prior)]:
            self.level(self.books[company], "operating_margin", margin, end, count, key)
        _require(len({row.line for row in b.rows}) == len(b.rows), "Duplicate bridge line.")
        for row in b.rows:
            self.replay(row.node_id)
            n = self.draft.nodes[row.node_id]
            _require(n.op == "change_bps" and n.value == row.contribution_bps, "Bridge contribution differs.")
            before, after = self.args(n)
            for ratio, margin, company in [(before, prior, baseline), (after, now, issuer)]:
                _require(ratio.op == "divide" and ratio.inputs[1] == margin.inputs[1], "Wrong cost basis.")
                cost = self.args(ratio)[0]
                _require(
                    ratio.start == cost.start == margin.start and ratio.end == margin.end,
                    "Cost and margin periods differ.",
                )
                self.flow(self.books[company], row.line, cost, margin.end, count, key)
        if b.other_node_id:
            self.replay(b.other_node_id)
            _require(self.draft.nodes[b.other_node_id].value == b.other_bps, "Incorrect residual.")
        _require(
            b.total_bps - sum((row.contribution_bps for row in b.rows), _ZERO) == b.other_bps,
            "Bridge contributions do not reconcile.",
        )


def _rolled(rows: tuple[FactRow, ...]) -> Decimal:
    return rows[0].value if len(rows) == 1 else rows[0].value - rows[1].value + rows[2].value


def _order(ranking: Ranking, plan: ComparisonPlan, cells: list[Cell]) -> str:
    intent = plan.intent
    metric = ranking.metric_id
    _require(ranking.order == intent.order, "Wrong ordering direction.")
    latest = intent.window.kind == "latest_quarter"
    change = "yoy" if latest else "change"
    basis = "quarter" if latest else "ttm"
    if intent.goal == "rank_change" or (intent.theme and metric == "revenue"):
        basis = change
    lookup: dict[tuple[str, str, str], Cell] = {
        (c.issuer_id, c.metric_id, c.basis): c
        for c in cells
        if c.issuer_id in plan.windows and c.end == plan.windows[c.issuer_id].quarter_ends[-1]
    }
    rows = {r.issuer_id: r for r in ranking.rows}
    _require(len(rows) == len(ranking.rows) and set(rows) == set(intent.issuers), "Missing or duplicate ranking row.")
    values: dict[str, Decimal] = {}
    comparable = 0
    for issuer in intent.issuers:
        row = rows[issuer]
        cell = lookup.get((issuer, metric, basis))
        qualifies: bool | None = None
        if cell and cell.value is not None:
            _require(row.cell_id == cell.cell_id, "Wrong objective cell.")
            qualifies = True
            for condition in intent.conditions:
                guard = lookup.get((issuer, condition.metric_id, change))
                if guard is None or guard.value is None:
                    qualifies = None
                    break
                if guard.value == 0 or (guard.value > 0) != (condition.direction == "up"):
                    qualifies = False
                    break
            if qualifies:
                values[issuer] = cell.value
            comparable += int(qualifies is not None)
        else:
            _require(
                row.cell_id is None or (cell is not None and row.cell_id == cell.cell_id), "Wrong missing objective."
            )
        _require(
            row.qualifies == qualifies and (qualifies or (row.position is None and bool(row.reason))),
            "Qualification, missing data or exclusion differs.",
        )
    ordered = sorted(values, key=values.__getitem__, reverse=intent.order == "max")
    _require([r.issuer_id for r in ranking.rows[: len(values)]] == ordered, "Ranking order differs.")
    unit = METRICS[metric].unit
    tolerance = Decimal("0.0001")
    if basis == change:
        tolerance = Decimal("0.001") if unit == "USD" else Decimal(1)
    elif unit == "USD":
        tolerance = _ZERO
    anchor = _ZERO
    position = 0
    top = []
    for index, issuer in enumerate(ordered, 1):
        if not position or (values[issuer] != anchor and abs(values[issuer] - anchor) >= tolerance):
            position, anchor = index, values[issuer]
        _require(rows[issuer].position == position, "Rank or tie differs.")
        if position == 1:
            top.append(issuer)
    leader = top[0] if len(top) == 1 and comparable >= 2 else None
    _require(ranking.leader == leader, "Wrong leader.")
    if comparable < 2:
        return "insufficient"
    if not ordered:
        return "none_qualifies"
    return "leader" if leader else "tie"


def _rankings(draft: Draft, plan: ComparisonPlan) -> None:
    intent = plan.intent
    if intent.goal not in ("rank_level", "rank_change"):
        _require(not draft.rankings and not draft.conclusion.leader, "Unexpected ranking.")
        return
    expected = [m for m in intent.metrics if m != "rnd_intensity"] if intent.theme else [intent.objective]
    _require(
        len(draft.rankings) == len(expected) and {r.metric_id for r in draft.rankings} == set(expected),
        "Objective differs from the request.",
    )
    kinds = [_order(r, plan, draft.cells) for r in draft.rankings]
    primary = [r for r in draft.rankings if r.primary]
    leaders = {r.leader for r in draft.rankings}
    if intent.theme and (len(leaders) > 1 or None in leaders):
        _require(
            not primary and draft.conclusion.leader is None and draft.conclusion.kind in ("split", "insufficient"),
            "No single leader across measures.",
        )
    else:
        _require(
            len(primary) == 1 and draft.conclusion.leader == primary[0].leader and draft.conclusion.kind == kinds[0],
            "Conclusion disagrees with ranking.",
        )


_NUMBER = re.compile(
    r"(?<!\w)(?P<sign>[+\u2212-]?)(?P<currency>\$|USD\s+)?"
    r"(?P<number>\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(?P<unit>%|\u00d7|(?:percent|bps?|basis points?|[kmbt]|mn|bn|thousand|million|billion|trillion|"
    r"dollars?|USD|x|times|days?|weeks?)\b)?",
    re.I,
)
_MONEY_SCALE = {
    "k": 3,
    "thousand": 3,
    "m": 6,
    "mn": 6,
    "million": 6,
    "b": 9,
    "bn": 9,
    "billion": 9,
    "t": 12,
    "trillion": 12,
    "dollar": 0,
    "dollars": 0,
    "usd": 0,
}
_DATE = re.compile(r"(?<![\d$])\d{4}-\d\d-\d\d(?:T\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?)?(?!\w)")


def _named(text: str, plan: ComparisonPlan) -> list[str]:
    keys = "|".join(re.escape(k) for k in sorted(plan.intent.issuers, key=len, reverse=True))
    return re.findall(rf"(?<![\w.])(?:{keys})(?!\w)", text)


def _numbers(
    text: str,
    cells: list[Cell],
    plan: ComparisonPlan,
    *,
    headline: bool = False,
    test: str = "",
    bridges: list[CostBridge] | None = None,
) -> bool:
    # Separate calendar references, filing forms and sensitivity counts from financial amounts.
    for stamp in _DATE.findall(text):
        try:
            if date.fromisoformat(stamp[:10]) > plan.as_of.date():
                return False
        except ValueError:
            return False
    text = _DATE.sub(" ", text)
    text = re.sub(r"\b(?:8-K|10-[KQ])(?:/A)?\b", " ", text)
    if test in {"drop_one_quarter", "same_quarter_breadth"}:
        text = re.sub(r"\b[0-4]\s*(?:of|/)\s*(?:4|four)\b", " ", text)
    if test == "extra_week":
        text = re.sub(r"\b53(?:rd |-)week\b", " ", text)
    for match in _NUMBER.finditer(text):
        value = Decimal(match["number"].replace(",", ""))
        if match["sign"] in ("\u2212", "-"):
            value = -value
        suffix = (match["unit"] or "").lower()
        if match["currency"] and suffix and suffix not in _MONEY_SCALE:
            return False
        if suffix in ("day", "days"):
            ends = [w.quarter_ends[-1] for w in plan.windows.values() if w.quarter_ends]
            if not ends or value not in {(max(ends) - min(ends)).days, *(w.skew_days for w in plan.windows.values())}:
                return False
            continue
        if suffix in ("week", "weeks"):
            if not any(value in [*w.weeks, sum(w.weeks[-4:]), sum(w.weeks[:4])] for w in plan.windows.values()):
                return False
            continue
        if suffix in ("%", "percent"):
            unit, scale, places = "fraction", Decimal(100), Decimal("0.01")
        elif suffix in ("bps", "bp", "basis point", "basis points"):
            unit, scale, places = "bps", Decimal(1), Decimal("0.1")
        elif suffix in _MONEY_SCALE or match["currency"]:
            unit, scale, places = "USD", Decimal(1).scaleb(-_MONEY_SCALE.get(suffix, 0)), Decimal("0.1")
        else:
            unit, scale, places = "times", Decimal(1), Decimal("0.01")
        if (test, unit, value) in {
            ("single_source_step", "fraction", 150),
            ("non_operating_income", "times", Decimal("0.8")),
            ("unmapped_item", "bps", 5),
        }:
            continue
        if (
            unit == "bps"
            and bridges
            and test in {"unmapped_item", "single_source_step"}
            and any(
                amount.quantize(places, rounding=ROUND_HALF_UP) == value
                for b in bridges
                for amount in [b.total_bps, b.other_bps, *(r.contribution_bps for r in b.rows)]
            )
        ):
            continue
        candidates = cells
        if headline:
            # A figure belongs to the company named most recently before it.
            named = _named(text[: match.start()], plan)
            candidates = [c for c in cells if c.issuer_id == named[-1]] if named else cells
        if not any(
            c.value is not None
            and c.unit == unit
            and (c.value * scale).quantize(places, rounding=ROUND_HALF_UP) == value
            for c in candidates
        ):
            return False
    # A digit left over is a figure in a form that was not recognised, such as USD5m.
    # A company without a ticker is named by its SEC number.
    for issuer in plan.intent.issuers:
        text = text.replace(issuer, " ")
    return not re.search(r"\d", _NUMBER.sub(" ", text))


def _plain(text: str, plan: ComparisonPlan) -> bool:
    """Accept only dates and the registered inventory threshold in text that cites no value."""
    return _numbers(text.replace("at least 1% of positive trailing revenue", " "), [], plan)


def _wording(draft: Draft, plan: ComparisonPlan) -> str | None:
    """Rebuild the ranking definition and headline from results that have already been verified."""
    intent = plan.intent
    latest = intent.window.kind == "latest_quarter"
    for ranking in draft.rankings:
        basis: Basis = "quarter" if latest else "ttm"
        if intent.goal == "rank_change" or (intent.theme and ranking.metric_id == "revenue"):
            basis = "yoy" if latest else "change"
        if ranking.definition != define(ranking.metric_id, intent.order, basis, intent.conditions):
            return "ranking"
    partial = {c.issuer_id for c in draft.cells} != set(intent.issuers) or any(
        row.qualifies is None for ranking in draft.rankings for row in ranking.rows
    )
    expected = conclude(intent, list(draft.rankings), draft.cells, partial)
    found = draft.conclusion
    same = (found.kind, found.headline, found.strength == "partial") == (
        expected.kind,
        expected.headline,
        expected.strength == "partial",
    )
    notes = {c.finding for c in draft.challenges} | {"The ranking depends on the definition.", expected.detail}
    detail = found.detail
    for note in sorted(notes, key=len, reverse=True):
        detail = detail.replace(note, "")
    return None if same and not detail.strip() else "headline"


_SEGMENTS = json.loads((ROOT / "segment_terms.json").read_text("utf-8"))
_SCOPE = re.compile(
    r"\b(?:segments?|division|geographic|north america|international|domestic|EMEA|APAC|"
    r"Europe|Asia|United States|U\.S\.|cloud|advertising|data center|gaming|"
    + "|".join(map(re.escape, _SEGMENTS))
    + r")\b",
    re.I,
)
_UP = re.compile(r"\b(?:increas\w*|grew|growth|higher|rose|ris(?:e|en|ing)|up)\b", re.I)
_DOWN = re.compile(r"\b(?:decreas\w*|declin\w*|lower|fell|down|reduc\w+|drop\w*)\b", re.I)
_AMOUNT = re.compile(
    r"(?P<prefix>\$)?(?P<number>\d[\d,]*(?:\.\d+)?)\s*(?P<unit>%|percent\b|"
    r"trillion\b|billion\b|million\b|thousand\b|bn\b|[mb]\b)?",
    re.I,
)


def _reconciles(text: str, current: FactRow, prior: FactRow, supported: bool) -> bool:
    delta = current.value - prior.value
    up, down = bool(_UP.search(text)), bool(_DOWN.search(text))
    if (up and delta <= 0) or (down and delta >= 0):
        return False
    amounts = 0
    for m in _AMOUNT.finditer(text):
        unit = (m["unit"] or "").lower()
        if not unit and not m["prefix"]:
            continue
        amounts += 1
        number = Decimal(m["number"].replace(",", ""))
        half = Decimal(5).scaleb(int(number.as_tuple().exponent) - 1)
        if unit in ("%", "percent"):
            if (
                prior.value <= 0
                or abs(number - abs(delta) * 100 / prior.value)
                > half + 100 * _rounding([current.value, prior.value]) / prior.value
            ):
                return False
        else:
            exponent = {"thousand": 3, "million": 6, "m": 6, "bn": 9, "b": 9, "billion": 9, "trillion": 12}.get(unit, 0)
            before = text[: m.start()].lower().rstrip()
            target = abs(delta) if up or down else current.value
            if before.endswith("from"):
                target = prior.value
            elif before.endswith(("to", "was", "were", "of")):
                target = current.value
            if abs(number.scaleb(exponent) - target) > half.scaleb(exponent) + _rounding([current.value, prior.value]):
                return False
    return amounts > 0 or (not supported and (up or down))


def _commentary(a: _Replay, claim: Claim) -> None:
    issuer, line = claim.claim_id.rsplit(".", 1)
    _require(claim.issuer_ids == [issuer] and bool(claim.passage_ids) and bool(claim.text.strip()), "Uncited quote.")
    cik = a.ciks[issuer]
    plan = a.plan
    book = a.books[issuer]
    filings = {f.accession: f for f in a.store.filings(cik, plan.as_of, plan.watermark)}
    phrases = load_glossary().lines.get(line, [line.replace("_", " ")])
    for key in claim.passage_ids:
        card = a.draft.passages[key]
        ref = filings[card.accession]
        _require(
            card.passage_id == key
            and card.issuer_id == issuer
            and ref.form in _FORMS
            and (card.form, card.available_at, card.period_end) == (ref.form, ref.available_at, ref.period_end)
            and card.url == _url(ref)
            and ref.period_end in plan.windows[issuer].quarter_ends[-4:],
            "Wrong issuer, filing or period.",
        )
        sources = a.store.passages(cik, [card.accession], plan.as_of, plan.watermark)
        source = {p.passage_id: p for p in sources}[key]
        _require(
            source.headings == card.headings and card.text in source.text and claim.text in card.text,
            "Quote is not verbatim.",
        )
        context = " ".join([*source.headings, source.text.split(". ", 1)[0], claim.text])
        _require(
            not _SCOPE.search(context)
            and any(
                re.search(r"\b" + re.escape(p) + r"\b", " ".join([*source.headings[-1:], claim.text]), re.I)
                for p in phrases
            ),
            "Wrong line or scope.",
        )
        text = claim.text.lower()
        # A current filing also discusses past comparisons. The first stated
        # year and explicit end date must describe this reporting period.
        year = re.search(r"(?<![\w$])(?:19|20)\d{2}\b", text)
        if year:
            _require(int(year[0]) == ref.period_end.year, "Quote concerns a different year.")
        stated = re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
        if stated:
            _require(stated[0] == ref.period_end.isoformat(), "Quote concerns a different period.")
        month = re.search(
            r"\b(january|february|march|april|may|june|july|august|september|october|november|december)"
            r" (\d{1,2}),? \d{4}",
            text,
        )
        if month:
            _require(
                month[1] == ref.period_end.strftime("%B").lower() and int(month[2]) == ref.period_end.day,
                "Quote concerns a different period.",
            )
        periods = [
            (start, end, group[line])
            for (acc, start, end), group in book.filing.items()
            if acc == card.accession and line in group and start
        ]
        reconciled = False
        for start, end, current in periods:
            if end != ref.period_end or current.fact_id in book.conflicts:
                continue
            days = (end - start).days + 1
            spans = {
                "quarter": (77, 120),
                "three months": (77, 120),
                "six months": (150, 210),
                "nine months": (235, 300),
                "fiscal year": (350, 380),
                "year ended": (350, 380),
            }
            if any(word in text and not lo <= days <= hi for word, (lo, hi) in spans.items()):
                continue
            for earlier, prev_end, prior in periods:
                if (
                    350 <= (end - prev_end).days <= 380
                    and 350 <= (start - earlier).days <= 380
                    and prior.fact_id not in book.conflicts
                    and _reconciles(text, current, prior, claim.status == "supported")
                ):
                    reconciled = True
        _require(reconciled, "Quote direction, period or amount does not reconcile within the filing.")


def verify(
    draft: Draft, plan: ComparisonPlan, store: FinancialStore, concepts: ConceptMap | None = None
) -> Verification:
    """Reopen evidence and report correction subjects without modifying the draft."""
    with localcontext() as context:
        context.prec = 40
        a = _Replay(draft, plan, store, concepts or load_concepts())
        a.eligible()
        a.alignment()
        errors = (KeyError, IndexError, ArithmeticError, ValueError)
        for cell in draft.cells:
            if cell.status == "available":
                try:
                    a.cell(cell)
                    a.flags(cell)
                except errors as exc:
                    a.fail("lineage", cell.cell_id, str(exc))
        if not draft.bridges:
            a.skipped["bridge"] = set()
        for bridge in draft.bridges:
            try:
                a.bridge(bridge)
            except errors as exc:
                a.fail("bridge", bridge.total_node_id or bridge.subject, str(exc))
        if not a.tested_identity:
            a.skipped["identity"] = set()
        if not a.tested_roll:
            a.skipped["roll_forward"] = set()
        try:
            _rankings(draft, plan)
        except errors as exc:
            a.fail("ranking", "ranking", str(exc))
        ranked = [
            a.cells[r.cell_id]
            for ranking in draft.rankings
            for r in ranking.rows
            if r.qualifies and r.cell_id in a.cells
        ]
        if not _numbers(draft.conclusion.headline, ranked or draft.cells, plan, headline=True):
            a.fail("text_numbers", "headline", "Headline contains an unsupported number.")
        if not _numbers(draft.conclusion.detail, draft.cells, plan, headline=True):
            a.fail("text_numbers", "headline", "Conclusion detail contains an unsupported number.")
        named = _named(draft.conclusion.headline, plan)
        if named[:1] != ([draft.conclusion.leader] if draft.conclusion.leader else []):
            a.fail("text_numbers", "headline", "Headline names a different leader.")
        # These texts explain a result or a missing value. They never need an amount of their own.
        for ranking in draft.rankings:
            if not all(_plain(r.reason, plan) for r in ranking.rows):
                a.fail("text_numbers", "ranking", "Ranking reason contains an unsupported number.")
        for cell in draft.cells:
            if cell.gap and (
                _weekly_roots(cell)
                or set(cell.flags) - _FLAGS
                or cell.gap.concept not in a.concepts.concepts.keys() | METRICS.keys()
                or not _plain(cell.gap.detail, plan)
            ):
                a.fail("text_numbers", cell.cell_id, "Missing value carries an unsupported number or flag.")
        for key, node in draft.nodes.items():
            if not _plain(node.label, plan):
                a.fail("text_numbers", key, "Calculation label contains an unsupported number.")
        for ranking in draft.rankings:
            cited = [a.cells[r.cell_id] for r in ranking.rows if r.cell_id in a.cells]
            if not _numbers(ranking.definition, cited, plan, headline=True):
                a.fail("text_numbers", "ranking", "Ranking definition contains an unsupported number.")
        for challenge in draft.challenges:
            cited = [a.cells[k] for k in challenge.cell_ids if k in a.cells]
            if not _numbers(challenge.finding, cited, plan, test=challenge.test, bridges=draft.bridges):
                a.fail("text_numbers", "headline", f"Unsupported number in {challenge.test} finding.")
        commentary = False
        for claim in draft.claims:
            if claim.status == "withdrawn":
                continue
            if claim.kind == "commentary":
                commentary = True
                try:
                    _commentary(a, claim)
                except errors as exc:
                    a.fail("commentary", claim.claim_id, str(exc))
            elif (
                not claim.cell_ids
                or any(k not in a.cells for k in claim.cell_ids)
                or not _numbers(claim.text, [a.cells[k] for k in claim.cell_ids], plan)
            ):
                a.fail("text_numbers", claim.claim_id, "Unsupported claim or number.")
        if not commentary:
            a.skipped["commentary"] = set()
        if not a.problems and (subject := _wording(draft, plan)):
            a.fail("text_numbers", subject, "Published wording differs from the verified ranking.")
        return a.result()
