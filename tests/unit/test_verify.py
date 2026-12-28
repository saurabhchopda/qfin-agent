"""Hand-built statements and independently seeded faults. No producer fixtures."""

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, localcontext
from hashlib import sha256

import pytest

from qfin_agent.comparison.contracts import (
    BridgeRow,
    Challenge,
    Claim,
    ComparisonIntent,
    ComparisonPlan,
    Conclusion,
    CostBridge,
    Draft,
    FactCard,
    IssuerWindow,
    PassageCard,
    Ranking,
    RankRow,
    Window,
)
from qfin_agent.comparison.verify import verify
from qfin_agent.financials.contracts import (
    Basis,
    Cell,
    Entity,
    FilingRef,
    Node,
    Op,
    PassageRow,
    RawFact,
    Unit,
    fact_id,
    node_id,
)
from qfin_agent.financials.registry import load_concepts
from qfin_agent.financials.store import FinancialStore, IngestBatch

START = date(2024, 1, 1)
ENDS = [date(2024, m, d) for m, d in [(3, 31), (6, 30), (9, 30), (12, 31)]]
END = ENDS[-1]
FILED = datetime(2025, 2, 1, tzinfo=UTC)
CUTOFF = datetime(2025, 3, 1, tzinfo=UTC)
QUOTE = "Research and development increased by $2 million, or 20%."
CONCEPTS = load_concepts()


def _ref(issuer: str, when: datetime = FILED, accession: str = "") -> FilingRef:
    return FilingRef(
        accession=accession or issuer,
        cik=1 if issuer == "A" else 2,
        form="10-K",
        period_end=END,
        filed_on=when.date(),
        accepted_at=when,
        available_at=when,
    )


def _url(ref: FilingRef) -> str:
    folder = f"https://www.sec.gov/Archives/edgar/data/{ref.cik}/{ref.accession.replace('-', '')}"
    return f"{folder}/{ref.primary_document or ref.accession + '-index.html'}"


def _raw(ref: FilingRef, tag: str, value: int, start: date = START, end: date = END) -> RawFact:
    amount = Decimal(value)
    key = fact_id(ref.accession, tag, "USD", start, end, amount)
    return RawFact(
        fact_id=key, cik=ref.cik, accession=ref.accession, tag=tag, unit="USD", start=start, end=end, value=amount
    )


def _node(
    d: Draft,
    op: Op,
    amount: Decimal,
    unit: Unit,
    args: list[Node],
    start: date = START,
    end: date = END,
    source: str | None = None,
) -> Node:
    inputs = [n.node_id for n in args]
    key = node_id(op, inputs, amount, unit, start, end, source)
    n = Node(node_id=key, op=op, label=op, value=amount, unit=unit, start=start, end=end, inputs=inputs, fact_id=source)
    d.nodes[key] = n
    return n


def _leaf(d: Draft, ref: FilingRef, raw: RawFact, concept: str) -> Node:
    d.facts[raw.fact_id] = FactCard(
        issuer_id="A" if ref.cik == 1 else "B",
        concept=concept,
        form=ref.form,
        filed_on=ref.filed_on,
        available_at=ref.available_at,
        url=_url(ref),
        **raw.model_dump(exclude={"cik"}),
    )
    return _node(d, "fact", raw.value, "USD", [], raw.start or START, raw.end, raw.fact_id)


def _cell(issuer: str, n: Node, *, quarter: bool = False) -> Cell:
    metric = "revenue" if quarter else "operating_margin"
    basis: Basis = "quarter" if quarter else "ttm"
    return Cell(
        cell_id=f"{issuer}.{metric}.{basis}.{n.end}",
        issuer_id=issuer,
        metric_id=metric,
        basis=basis,
        start=n.start,
        end=n.end,
        status="available",
        value=n.value,
        unit=n.unit,
        node_id=n.node_id,
        gap=None,
    )


DEFINITION = "Highest operating margin over the latest four quarters."
HEADLINE = "A leads. A 30.00% versus B 20.00%. " + DEFINITION
DESCRIBED = "Reported measures by company"
NONE = "No requested measure is available for comparison."
ONE = "No requested measure has figures for two companies."


def _case(
    *,
    annual_error: int = 0,
    alternate: int = 0,
    quote: str = QUOTE,
    heading: str = "Expenses",
    omit_annual: bool = False,
    profit_b: int = 20,
) -> tuple[Draft, ComparisonPlan, FinancialStore]:
    store = FinancialStore()
    intent = ComparisonIntent(
        status="ok",
        issuers=["A", "B"],
        goal="rank_level",
        objective="operating_margin",
        metrics=["operating_margin", "revenue"],
        reading="Compare margins.",
        window=Window(kind="ttm", quarters=4),
    )
    windows = {i: IssuerWindow(issuer_id=i, quarter_ends=ENDS, weeks=[13] * 4, skew_days=0) for i in intent.issuers}
    d = Draft([], {}, {}, [], [], [], Conclusion(kind="leader", leader="A", headline=HEADLINE, detail=""))
    margins = []
    costs = []
    for issuer, profit in [("A", 30), ("B", profit_b)]:
        ref = _ref(issuer)
        entity = Entity(
            cik=ref.cik,
            issuer_id=issuer,
            name=issuer,
            tickers=[],
            aliases=[],
            sic=None,
            fiscal_year_end="1231",
            template="general",
        )
        facts = []
        totals = []
        for concept, amount in [("revenue", 100), ("operating_income", profit), ("cost_of_revenue", 100 - profit)]:
            tag = CONCEPTS.concepts[concept].tags[0]
            quarters = []
            for index, end in enumerate(ENDS):
                start = START if not index else ENDS[index - 1] + timedelta(days=1)
                raw = _raw(ref, tag, amount, start, end)
                facts.append(raw)
                quarters.append(_leaf(d, ref, raw, concept))
            discrepancy = annual_error if issuer == "A" and concept == "revenue" else 0
            if not omit_annual:
                facts.append(_raw(ref, tag, 4 * amount + discrepancy))
            totals.append(_node(d, "sum", Decimal(4 * amount), "USD", quarters))
        revenue, income, cost = totals
        margins.append(_node(d, "divide", Decimal(profit) / 100, "fraction", [income, revenue]))
        costs.append(_node(d, "divide", Decimal(100 - profit) / 100, "fraction", [cost, revenue]))
        d.cells.append(_cell(issuer, margins[-1]))
        passages = []
        if issuer == "A":
            if alternate:
                facts.extend(
                    [
                        _raw(ref, "SalesRevenueNet", alternate, START, ENDS[0]),
                        _raw(ref, "CostsAndExpenses", 55, START, ENDS[0]),
                    ]
                )
            tag = "ResearchAndDevelopmentExpense"
            facts.extend([_raw(ref, tag, 12_000_000), _raw(ref, tag, 10_000_000, date(2023, 1, 1), date(2023, 12, 31))])
            pid = "A#mda-1@mda-1"
            passages.append(
                PassageRow(
                    passage_id=pid,
                    accession="A",
                    ordinal=1,
                    headings=[heading],
                    text=quote,
                    text_sha256=sha256(quote.encode()).hexdigest(),
                )
            )
            d.passages[pid] = PassageCard(
                passage_id=pid,
                issuer_id=issuer,
                accession="A",
                form="10-K",
                period_end=END,
                headings=[heading],
                text=quote,
                available_at=FILED,
                url=_url(ref),
            )
            d.claims.append(
                Claim(
                    claim_id="A.research_development",
                    kind="commentary",
                    text=quote,
                    issuer_ids=["A"],
                    cell_ids=[],
                    passage_ids=[pid],
                    status="supported",
                )
            )
        store.ingest(IngestBatch(entities=[entity], filings=[ref], facts=facts, passages=passages))
    spread = Decimal(30 - profit_b) * 100
    total = _node(d, "change_bps", spread, "bps", margins)
    contribution = _node(d, "change_bps", spread, "bps", costs[::-1])
    row = BridgeRow(line="cost_of_revenue", contribution_bps=contribution.value, node_id=contribution.node_id)
    d.bridges.append(
        CostBridge(
            kind="between_companies",
            subject="A",
            baseline="B",
            total_bps=total.value,
            rows=[row],
            other_bps=Decimal(0),
            complete=True,
            total_node_id=total.node_id,
        )
    )
    rows = [
        RankRow(issuer_id=c.issuer_id, position=i, cell_id=c.cell_id, qualifies=True, reason="Comparable.")
        for i, c in enumerate(d.cells, 1)
    ]
    d.rankings.append(
        Ranking(definition=DEFINITION, metric_id="operating_margin", order="max", rows=rows, leader="A", primary=True)
    )
    plan = ComparisonPlan(intent, CUTOFF, windows, intent.metrics, [], store.watermark(), CONCEPTS.sha256)
    return d, plan, store


def _failures(d: Draft, p: ComparisonPlan, s: FinancialStore) -> set[tuple[str, str]]:
    return {(o.check, o.subject) for o in verify(d, p, s).objections}


def test_clean_and_single_route() -> None:
    result = verify(*_case())
    assert not result.objections
    assert len(result.checks) == 9
    assert all(c.status == "pass" for c in result.checks)
    result = verify(*_case(omit_annual=True))
    assert not result.objections
    assert any(
        c.check == "roll_forward" and c.status == "not_run" and "single_route" in c.detail for c in result.checks
    )


@pytest.mark.parametrize("factor", [-1, 1000])
def test_sign_and_scale(factor: int) -> None:
    d, p, s = _case()
    c = d.cells[0]
    assert c.value
    d.cells[0] = c.model_copy(update={"value": c.value * factor})
    assert ("lineage", c.cell_id) in _failures(d, p, s)


@pytest.mark.parametrize("wrong", ["tag", "period"])
def test_valid_rehashed_fact_for_wrong_concept_or_period(wrong: str) -> None:
    d, p, s = _case()
    ref = _ref("A")
    tag = "OperatingIncomeLoss" if wrong == "tag" else "Revenues"
    start = END.replace(month=10, day=1) if wrong == "tag" else START
    end = END if wrong == "tag" else ENDS[0]
    raw = _raw(ref, tag, 30 if wrong == "tag" else 100, start, end)
    node = _leaf(d, ref, raw, "operating_income" if wrong == "tag" else "revenue")
    c = _cell("A", node, quarter=True)
    if wrong == "period":
        c = c.model_copy(update={"end": END})
    d.cells.append(c)
    assert ("lineage", c.cell_id) in _failures(d, p, s)


@pytest.mark.parametrize("fault", ["stale", "mismatched", "recast"])
def test_derived_quarter_compares_exact_vintages(fault: str) -> None:
    d, p, s = _case()
    # A different series with no reported Q4. The long leg was subsequently
    # repeated or restated. Only a compatible short leg can unlock a recast.
    d = replace(
        d,
        cells=[],
        nodes={},
        facts={},
        rankings=[],
        bridges=[],
        conclusion=Conclusion(kind="insufficient", strength="partial", headline=NONE, detail=""),
    )
    p = replace(p, intent=p.intent.model_copy(update={"goal": "describe"}))
    ref1 = _ref("A", FILED, "old")
    ref2 = _ref("A", FILED + timedelta(days=3), "new")
    ref3 = _ref("A", FILED + timedelta(days=5), "late")
    tag = "PaymentsToAcquirePropertyPlantAndEquipment"
    old = _raw(ref1, tag, 401)
    short = _raw(ref1, tag, 301, START, ENDS[2])
    new = _raw(ref2, tag, 405 if fault == "recast" else 401)
    late = _raw(ref3, tag, 303, START, ENDS[2])
    s.ingest(IngestBatch(filings=[ref1, ref2, ref3], facts=[old, short, new, late]))
    p = replace(p, watermark=s.watermark())

    def add(long: RawFact, bottom: RawFact) -> Cell:
        leaves = [
            _leaf(d, ref1 if long == old else ref2, long, "capital_expenditure"),
            _leaf(d, ref1 if bottom == short else ref3, bottom, "capital_expenditure"),
        ]
        n = _node(d, "subtract", long.value - bottom.value, "USD", leaves, ENDS[2] + timedelta(days=1))
        return _cell("A", n, quarter=True).model_copy(
            update={"metric_id": "capital_expenditure", "cell_id": f"A.capital_expenditure.quarter.{END}"}
        )

    d.cells.append(add(old if fault == "recast" else new, short))
    assert not _failures(d, p, s)
    bad = add(old if fault == "stale" else new, late if fault == "mismatched" else short)
    d.cells[0] = bad
    assert ("lineage", bad.cell_id) in _failures(d, p, s)


def test_snapshot_and_public_clocks_are_independent() -> None:
    d, p, s = _case()
    for offset in (1, -1):
        ref = _ref("A", CUTOFF + timedelta(days=offset), str(offset))
        raw = _raw(ref, "Revenues", 401)
        s.ingest(IngestBatch(filings=[ref], facts=[raw]))
        assert not _failures(d, p, s)
        altered = replace(d, facts=d.facts.copy(), nodes=d.nodes.copy())
        _leaf(altered, ref, raw, "revenue")
        altered.facts[raw.fact_id] = altered.facts[raw.fact_id].model_copy(update={"available_at": FILED})
        plan = replace(p, watermark=s.watermark()) if offset > 0 else p
        assert ("eligible", "LEAKAGE") in _failures(altered, plan, s)


def test_identity_and_rounding_tolerance() -> None:
    d, p, s = _case(alternate=85)
    assert ("identity", d.cells[0].cell_id) in _failures(d, p, s)
    result = verify(*_case(alternate=76))
    assert not result.objections
    assert any("unmapped_item" in c.detail for c in result.checks)
    assert not _failures(*_case(annual_error=4))
    d, p, s = _case(annual_error=5)
    assert ("roll_forward", d.cells[0].cell_id) in _failures(d, p, s)


def test_alignment_ranking_bridge_and_headline() -> None:
    d, p, s = _case()
    p.windows["A"].quarter_ends[1] = ENDS[0]
    d.rankings[0].rows.reverse()
    bridge = d.bridges[0]
    bridge.rows[0] = bridge.rows[0].model_copy(update={"contribution_bps": Decimal(999)})
    d = replace(d, conclusion=d.conclusion.model_copy(update={"headline": "A 20.00% versus B 30.00%."}))
    assert {
        ("alignment", "A"),
        ("ranking", "ranking"),
        ("bridge", bridge.total_node_id),
        ("text_numbers", "headline"),
    } <= _failures(d, p, s)


def test_between_company_bridge_uses_requested_period_even_when_margins_are_identical() -> None:
    d, annual, s = _case()
    conclusion = Conclusion(kind="descriptive", strength="partial", headline=DESCRIBED, detail="")
    d = replace(d, rankings=[], conclusion=conclusion)
    annual = replace(annual, intent=annual.intent.model_copy(update={"goal": "describe", "objective": None}))
    latest = replace(
        annual, intent=annual.intent.model_copy(update={"window": Window(kind="latest_quarter", quarters=4)})
    )
    bridge = d.bridges[0]
    assert not _failures(d, annual, s)
    assert _failures(d, latest, s) == {("bridge", bridge.total_node_id)}

    start = ENDS[2] + timedelta(days=1)

    def quarter_spread(key: str) -> Node:
        spread = d.nodes[key]
        ratios = []
        for parent in spread.inputs:
            ratio = d.nodes[parent]
            # Each TTM operand is a four-quarter sum. Q4 alone gives the same ratio.
            operands = [d.nodes[d.nodes[k].inputs[-1]] for k in ratio.inputs]
            ratios.append(_node(d, "divide", ratio.value, "fraction", operands, start))
        return _node(d, "change_bps", spread.value, "bps", ratios, start)

    assert bridge.total_node_id
    total = quarter_spread(bridge.total_node_id)
    del d.nodes[bridge.total_node_id]
    d.bridges[0] = bridge.model_copy(update={"total_node_id": total.node_id})
    assert _failures(d, latest, s) == {("bridge", total.node_id)}  # Still uses annual costs.
    row = bridge.rows[0]
    quarterly = row.model_copy(update={"node_id": quarter_spread(row.node_id).node_id})
    for ratio_id in d.nodes.pop(row.node_id).inputs:
        cost_sum = d.nodes.pop(ratio_id).inputs[0]
        for old in d.nodes.pop(cost_sum).inputs[:-1]:
            fact = d.nodes.pop(old).fact_id
            assert fact
            del d.facts[fact]
    d.bridges[0] = d.bridges[0].model_copy(update={"rows": [quarterly]})
    # The cells still hold trailing margins, which do not answer a question about the latest quarter.
    d = replace(d, conclusion=conclusion.model_copy(update={"kind": "insufficient", "headline": NONE}))
    assert not _failures(d, latest, s)
    assert _failures(d, annual, s) == {("bridge", total.node_id)}


@pytest.mark.parametrize("fault", ["scope", "period", "direction", "amount", "verbatim", "line", "accession"])
def test_quote_requires_source_scope_period_and_reconciliation(fault: str) -> None:
    quote = {"direction": QUOTE.replace("increased", "decreased"), "amount": QUOTE.replace("20%", "50%")}.get(
        fault, QUOTE
    )
    d, p, s = _case(quote=quote, heading="Cloud segment" if fault == "scope" else "Expenses")
    key = next(iter(d.passages))
    if fault == "period":
        d.passages[key] = d.passages[key].model_copy(update={"period_end": ENDS[2]})
    if fault == "accession":
        d.passages[key] = d.passages[key].model_copy(update={"accession": "B"})
    if fault == "verbatim":
        d.claims[0] = d.claims[0].model_copy(update={"text": QUOTE.lower()})
    if fault == "line":
        d.claims[0] = d.claims[0].model_copy(update={"claim_id": "A.cost_of_revenue"})
    assert _failures(d, p, s) == {("commentary", d.claims[0].claim_id)}


def test_tie_and_missing_company_do_not_name_a_leader() -> None:
    d, p, s = _case(profit_b=30)
    assert ("ranking", "ranking") in _failures(d, p, s)
    rows = d.rankings[0].rows
    rows[1] = rows[1].model_copy(update={"position": 1})
    d.rankings[0] = d.rankings[0].model_copy(update={"leader": None})
    d = replace(d, conclusion=Conclusion(kind="tie", headline="Tied under this definition.", detail=""))
    assert not _failures(d, p, s)
    d.cells.pop()
    rows[1] = rows[1].model_copy(
        update={"position": None, "cell_id": None, "qualifies": None, "reason": "Unavailable."}
    )
    d = replace(
        d,
        conclusion=Conclusion(
            kind="insufficient", strength="partial", headline="Fewer than two comparable companies.", detail=""
        ),
    )
    assert not _failures(d, p, s)
    d.rankings[0] = d.rankings[0].model_copy(update={"leader": "A"})
    assert _failures(d, p, s) == {("ranking", "ranking")}


def test_quote_dates_and_direction_only() -> None:
    for prefix in ["In 2023, ", "For the year ended September 30, 2024, ", "For the quarter, "]:
        assert _failures(*_case(quote=prefix + QUOTE)) == {("commentary", "A.research_development")}
    d, p, s = _case(quote="Research and development increased.")
    assert _failures(d, p, s) == {("commentary", "A.research_development")}
    d.claims[0] = d.claims[0].model_copy(update={"status": "related"})
    assert not _failures(d, p, s)


def test_claim_numbers_need_their_own_citations() -> None:
    d, p, s = _case()
    d.claims.append(
        Claim(
            claim_id="margin",
            kind="value",
            text="A's margin was 20.00%.",
            issuer_ids=["A"],
            cell_ids=[d.cells[0].cell_id],
            passage_ids=[],
            status="supported",
        )
    )
    assert _failures(d, p, s) == {("text_numbers", "margin")}


@pytest.mark.parametrize("difference", [0, 5])
def test_roll_forward_across_fiscal_year(difference: int) -> None:
    d, p, s = _case(annual_error=difference)
    end = date(2025, 3, 31)
    filing = _ref("A", datetime(2025, 4, 30, tzinfo=UTC), "next").model_copy(update={"period_end": end, "form": "10-Q"})
    revenue = _raw(filing, "Revenues", 101, date(2025, 1, 1), end)
    # A newer comparative Q1 must not replace the matching YTD in the FY subtraction.
    comparative = _raw(filing, "Revenues", 85, START, ENDS[0])
    s.ingest(IngestBatch(filings=[filing], facts=[revenue, comparative]))
    window = IssuerWindow(issuer_id="A", quarter_ends=[*ENDS[1:], end], weeks=[13] * 4, skew_days=0)
    p = replace(
        p,
        watermark=s.watermark(),
        as_of=filing.available_at,
        windows={"A": window},
        intent=p.intent.model_copy(update={"issuers": ["A"], "goal": "describe"}),
    )
    quarters = [
        _leaf(d, _ref("A"), _raw(_ref("A"), "Revenues", 100, ENDS[i - 1] + timedelta(days=1), ENDS[i]), "revenue")
        for i in range(1, 4)
    ]
    quarters.append(_leaf(d, filing, revenue, "revenue"))
    root = _node(d, "sum", Decimal(401), "USD", quarters, ENDS[0] + timedelta(days=1), end)
    cell = _cell("A", root).model_copy(update={"metric_id": "revenue", "cell_id": f"A.revenue.ttm.{end}"})
    d = replace(
        d,
        cells=[cell],
        facts={k: f for k, f in d.facts.items() if k in {q.fact_id for q in quarters}},
        nodes={n.node_id: n for n in [*quarters, root]},
        rankings=[],
        bridges=[],
        claims=[],
        passages={},
        conclusion=Conclusion(kind="insufficient", strength="partial", headline=ONE, detail=""),
    )
    assert _failures(d, p, s) == ({("roll_forward", cell.cell_id)} if difference else set())


@pytest.mark.parametrize("field", ["headline", "detail", "definition", "finding"])
@pytest.mark.parametrize("text", ["Fabricated 987654 bps.", "Fabricated 30.00 million.", "Wrong 30.00 basis points."])
def test_invalid_published_numbers(field: str, text: str) -> None:
    d, p, s = _case()
    if field == "definition":
        d.rankings[0] = d.rankings[0].model_copy(update={field: text})
    elif field == "finding":
        d.challenges.append(
            Challenge(test="period_skew", severity="informs", finding=text, cell_ids=[d.cells[0].cell_id])
        )
    else:
        d = replace(d, conclusion=d.conclusion.model_copy(update={field: text}))
    assert ("text_numbers", "ranking" if field == "definition" else "headline") in _failures(d, p, s)


def test_calendar_dates_and_period_skew_are_not_financial_values() -> None:
    d, p, s = _case()
    dated = f"Results as of {CUTOFF.isoformat()}."
    d = replace(d, conclusion=d.conclusion.model_copy(update={"detail": dated}))
    d.challenges.append(Challenge(test="newer_release", severity="qualifies", finding=dated, cell_ids=[]))
    d.challenges.append(
        Challenge(
            test="period_skew", severity="informs", finding="Both periods end on 2024-12-31, 0 days apart.", cell_ids=[]
        )
    )
    assert not _failures(d, p, s)
    d.challenges[1] = d.challenges[1].model_copy(update={"finding": "Periods end 999 days apart."})
    assert ("text_numbers", "headline") in _failures(d, p, s)


def test_fiscal_year_freshness_requires_a_recent_eligible_revenue_quarter() -> None:
    d, p, s = _case()
    p = replace(
        p,
        as_of=datetime(2025, 9, 30, tzinfo=UTC),
        intent=p.intent.model_copy(update={"window": Window(kind="fiscal_year", quarters=4)}),
    )
    for issuer in ["A", "B"]:
        end = date(2025, 6, 30)
        filing = _ref(issuer, datetime(2025, 8, 1, tzinfo=UTC), issuer + "-q").model_copy(
            update={"period_end": end, "form": "10-Q"}
        )
        revenue = _raw(filing, "Revenues", 125, date(2025, 4, 1), end)
        s.ingest(IngestBatch(filings=[filing], facts=[revenue]))
    assert _failures(d, p, s) == {("alignment", "A"), ("alignment", "B")}
    assert not _failures(d, replace(p, watermark=s.watermark()), s)


@pytest.mark.parametrize("orphan", ["fact", "leaf", "passage", "node"])
def test_no_detached_evidence_even_if_backdated(orphan: str) -> None:
    d, p, s = _case()
    if orphan == "passage":
        card = next(iter(d.passages.values()))
        d.passages["invented"] = card.model_copy(update={"passage_id": "invented"})
    elif orphan == "node":
        _node(d, "sum", Decimal(100), "USD", [next(iter(d.nodes.values()))])
    else:
        ref = _ref("A", CUTOFF + timedelta(days=2), "future")
        raw = _raw(ref, "Revenues", 123456)
        s.ingest(IngestBatch(filings=[ref], facts=[raw]))
        forged = raw.model_copy(update={"fact_id": "f-invented"})
        leaf = _leaf(d, ref.model_copy(update={"available_at": FILED}), forged, "revenue")
        if orphan == "fact":
            del d.nodes[leaf.node_id]
    failures = _failures(d, p, s)
    if orphan == "node":  # Genuine filing inputs, so remove the graph without reporting a cutoff breach.
        assert {check for check, _ in failures} == {"lineage"}
    else:
        assert ("eligible", "LEAKAGE") in failures


def test_withdrawn_quote_keeps_its_verified_passage_and_the_table() -> None:
    d, p, s = _case()
    d.claims[:] = [c.model_copy(update={"status": "withdrawn"}) if c.kind == "commentary" else c for c in d.claims]
    assert d.passages
    assert not _failures(d, p, s)
    key, card = next(iter(d.passages.items()))
    d.passages[key] = card.model_copy(update={"text": "Never filed."})
    assert ("eligible", "LEAKAGE") in _failures(d, p, s)


def test_per_week_growth_must_replay_its_own_root_and_underlying_amounts() -> None:
    d, p, s = _case()
    revenue = d.nodes[d.nodes[d.cells[0].node_id or ""].inputs[1]]
    raw = [d.nodes[revenue.inputs[i]] for i in (-1, 0)]
    with localcontext() as ctx:
        ctx.prec = 40
        adjusted = [
            _node(d, "scale", amount.value / 13, "USD", [amount], amount.start or START, amount.end) for amount in raw
        ]
    growth = _node(d, "growth", Decimal(0), "fraction", raw)
    weekly = _node(d, "growth", Decimal(0), "fraction", adjusted)
    c = Cell(
        cell_id=f"A.revenue.endpoint.{END}",
        issuer_id="A",
        metric_id="revenue",
        basis="endpoint",
        start=START,
        end=END,
        status="available",
        value=Decimal(0),
        unit="fraction",
        node_id=growth.node_id,
        gap=None,
        flags=[f"per_week_growth:{weekly.node_id}"],
    )
    d.cells.append(c)
    assert not _failures(d, p, s)
    d.nodes[weekly.node_id] = weekly.model_copy(update={"value": Decimal(967531)})
    assert _failures(d, p, s) == {("lineage", c.cell_id)}
    d.nodes[weekly.node_id] = weekly
    d.cells[-1] = c.model_copy(update={"flags": []})
    assert ("lineage", weekly.node_id) in _failures(d, p, s)


@pytest.mark.parametrize("text", ["USD987654 million", "EUR987654m", "_987654_ bps", "v2"])
def test_a_figure_joined_to_letters_is_still_a_figure(text: str) -> None:
    d, p, s = _case()
    rows = d.rankings[0].rows
    rows[1] = rows[1].model_copy(update={"reason": f"Fabricated {text}."})
    assert _failures(d, p, s) == {("text_numbers", "ranking")}


def test_wording_must_match_the_verified_result() -> None:
    d, p, s = _case()
    lower = replace(d, conclusion=d.conclusion.model_copy(update={"headline": HEADLINE.replace("High", "Low")}))
    assert _failures(lower, p, s) == {("text_numbers", "headline")}
    certain = replace(d, conclusion=d.conclusion.model_copy(update={"strength": "partial"}))
    assert _failures(certain, p, s) == {("text_numbers", "headline")}
    remark = replace(d, conclusion=d.conclusion.model_copy(update={"detail": "B has the better margin."}))
    assert _failures(remark, p, s) == {("text_numbers", "headline")}
    d.rankings[0] = d.rankings[0].model_copy(update={"definition": DEFINITION.replace("latest", "prior")})
    assert _failures(d, p, s) == {("text_numbers", "ranking")}
