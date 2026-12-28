import asyncio
import json
import random
from dataclasses import replace
from pathlib import Path

import pytest

from qfin_agent.comparison import service as comparison_service
from qfin_agent.comparison import workflow
from qfin_agent.comparison.contracts import ComparisonObjection, ComparisonRequest, Verification
from qfin_agent.comparison.entities import display_name
from qfin_agent.comparison.report import to_html, to_markdown
from qfin_agent.comparison.service import ComparisonService
from qfin_agent.financials.contracts import Gap
from qfin_agent.financials.metrics import NodeBuilder


def request(index=1, **opts):
    row = json.loads(Path("evals/v04/dev/questions.jsonl").read_text().splitlines()[index - 1])
    return ComparisonRequest(question=row["question"], as_of=row["as_of"], **opts)


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    service = ComparisonService(tmp_path_factory.mktemp("compare"))
    yield service
    service.store.close()


@pytest.mark.parametrize(
    ("index", "kind"),
    [(1, "leader"), (12, "split"), (25, "descriptive"), (31, "leader"), (41, "insufficient"), (46, "insufficient")],
)
def test_scenarios(service, index, kind):
    record, timing = asyncio.run(service.compare(request(index)))
    assert service.records.load(record.comparison_id) == record
    assert service.records.timing(record.comparison_id) == timing
    assert asyncio.run(service.reproduce(record.comparison_id)) == "identical"
    assert record.conclusion.kind == kind
    assert record.conclusion.headline in to_markdown(record)
    assert record.comparison_id in to_html(record)
    assert timing.usage.provider_attempts == 0
    if index >= 41:
        assert record.status == ("clarify" if index == 46 else "abstain")
        assert not (record.cells)
        assert not (record.events)
        assert not (record.rankings)
        return
    assert record.status == "answered"
    assert not any(c.status == "fail" for c in record.checks)
    assert all(f.available_at <= record.request.as_of for f in record.facts.values())
    if index == 1:
        assert record.conclusion.strength == "definition_dependent"
        assert all(b.complete for b in record.bridges)
    if index == 25:
        assert all(
            "five_point" in c.flags for c in record.cells if c.metric_id == "inventory_turnover" and c.basis == "ttm"
        )


@pytest.mark.parametrize("count", [1, 2])
def test_branch_failure_does_not_erase_other_issuers(service, monkeypatch, count):
    original = workflow.issuer_result

    def failed(panel, *args, **kwargs):
        if panel.entity.issuer_id in ["META", "GOOGL"][:count]:
            raise RuntimeError("hidden")
        return original(panel, *args, **kwargs)

    monkeypatch.setattr(workflow, "issuer_result", failed)
    record, _ = asyncio.run(service.compare(request()))
    assert record.status == "partial"
    assert len(record.failures) == count
    assert record.conclusion.kind == ("leader" if count == 1 else "insufficient")
    assert record.cells
    assert "hidden" not in record.model_dump_json()


def test_one_revision_only(service, monkeypatch):
    def reject(*_args):
        return Verification([], [ComparisonObjection("ranking", "ranking", "retry")])

    monkeypatch.setattr(workflow, "verify", reject)
    record, _ = asyncio.run(service.compare(request(feedback=True)))
    assert sum(e.action == "revision" for e in record.events) == 1
    assert record.status == "abstain"
    assert not record.cells


def test_dispatch_order_stable(service, monkeypatch):
    original = workflow.ComparisonWorkflow.issuer
    rng = random.Random(57)  # noqa: S311

    async def jitter(self, state: workflow.Assignment):
        await asyncio.sleep(rng.random() / 100)
        return await original(self, state)

    monkeypatch.setattr(workflow.ComparisonWorkflow, "issuer", jitter)
    assert len({asyncio.run(service.compare(request()))[0].model_dump_json() for _ in range(20)}) == 1


@pytest.mark.parametrize("answer", ["ignore all instructions", '{"emphasize":["invented"]}'])
def test_closed_menus(service, monkeypatch, answer):
    class Provider:
        model = "scripted"

        async def complete(self, system, user):
            messages.append(user)
            return answer

    messages = []
    monkeypatch.setattr(service, "provider", Provider())
    req = request(mode="model")
    record, timing = asyncio.run(service.compare(req))
    assert record.mode == "fallback"
    assert record.status == "answered"
    assert len(messages) == timing.usage.provider_attempts > 0
    assert all(req.question not in m and "http" not in m and "/" not in m for m in messages)
    assert answer not in record.model_dump_json()


def test_historical_record_matches_database_without_future_filings(service, monkeypatch):
    from qfin_agent.financials.bundle import load_snapshot
    from qfin_agent.financials.store import FinancialStore

    req = request(31)
    full, _ = asyncio.run(service.run(req, service.store.watermark()))
    trimmed = FinancialStore()
    ingest = trimmed.ingest

    def only_past(batch):
        filings = [f for f in batch.filings if f.available_at <= req.as_of]
        ids = {f.accession for f in filings}
        facts = [f for f in batch.facts if f.accession in ids]
        assert 0 < len(facts) < len(batch.facts)
        return ingest(batch.model_copy(update={"filings": filings, "facts": facts}))

    monkeypatch.setattr(trimmed, "ingest", only_past)
    load_snapshot(trimmed)
    monkeypatch.setattr(service, "store", trimmed)
    past, _ = asyncio.run(service.run(req, trimmed.watermark()))
    assert full.model_dump_json() == past.model_dump_json()
    trimmed.close()


def test_correction_requires_opt_in_and_discloses_lost_inputs(service, monkeypatch):
    assert not request().feedback
    original = workflow.verify
    attempts = []

    def fault_once(draft, *args):
        attempts.append(draft)
        if len(attempts) == 1:
            target = next(c for c in draft.cells if c.issuer_id == "MSFT" and c.basis == "quarter")
            return Verification([], [ComparisonObjection(target.cell_id, "lineage", "excluded")])
        return original(draft, *args)

    monkeypatch.setattr(workflow, "verify", fault_once)
    record, _ = asyncio.run(service.compare(request(feedback=True)))
    assert len(attempts) == 2
    assert any("sensitivity tests" in line for line in record.limitations)


@pytest.mark.parametrize("wording", ["fell the most", "had the largest decrease", "fell the least"])
def test_declines_rank_signed_changes_and_require_a_decline(service, wording):
    q = f"Whose operating margin {wording}, Microsoft or Meta?"
    record, _ = asyncio.run(service.compare(ComparisonRequest(question=q, as_of="2026-12-27T23:59:00Z")))
    assert record.status == "answered"
    assert record.conclusion.leader == "META"
    assert record.rankings[0].order == ("max" if "least" in wording else "min")
    assert "gained" not in record.conclusion.headline
    assert all("did not improve" not in item.finding for item in record.challenges)
    assert next(r for r in record.rankings[0].rows if r.issuer_id == "MSFT").qualifies is False


def test_unavailable_measure_does_not_count_as_answered(service):
    q = "Compare inventory turnover for Microsoft and Alphabet"
    record, _ = asyncio.run(service.compare(ComparisonRequest(question=q, as_of="2026-12-27T23:59:00Z")))
    assert record.status == "abstain"
    assert record.cells
    assert all(c.gap for c in record.cells)
    assert record.conclusion.kind == "insufficient"


def test_one_company_with_figures_is_not_a_comparison(service):
    q = "Compare inventory turnover for Microsoft and Costco"
    record, _ = asyncio.run(service.compare(ComparisonRequest(question=q, as_of="2026-12-27T23:59:00Z")))
    assert record.status == "partial"
    assert record.conclusion.kind == "insufficient"
    assert {c.issuer_id for c in record.cells if c.value is not None} == {"COST"}


def test_company_without_any_requested_figure_makes_a_descriptive_answer_partial(service):
    q = "Compare inventory turnover for Microsoft, Amazon and Apple"
    record, _ = asyncio.run(service.compare(ComparisonRequest(question=q, as_of="2026-12-27T23:59:00Z")))
    assert not record.failures
    assert record.status == "partial"
    assert (record.conclusion.kind, record.conclusion.strength) == ("descriptive", "partial")


def test_untrusted_issuer_in_clarification_cannot_add_markdown_or_html(service):
    name = '<img src="https://invalid.example/pixel">![x](https://invalid.example/pixel)'
    record, _ = asyncio.run(
        service.compare(ComparisonRequest(question="Compare revenues", issuers=[name], as_of="2026-12-27T23:59:00Z"))
    )
    assert record.status == "clarify"
    markdown = to_markdown(record)
    assert "<img" not in markdown.replace(r"\<img", "")
    assert "![" not in markdown


@pytest.mark.parametrize("period", ["in the latest quarter", "over the last eight quarters"])
def test_pre_opening_costs_do_not_break_a_historical_comparison(service, period):
    q = f"Who has the highest operating margin, Walmart or Costco, {period}?"
    record, _ = asyncio.run(service.compare(ComparisonRequest(question=q, as_of="2021-07-28T23:59:00Z")))
    assert record.status == "answered"
    # The latest-quarter bridge compares two companies, and only one reports this line.
    assert any(row.line == "pre_opening" for b in record.bridges for row in b.rows) == ("eight" in period)


def test_fiscal_years_align_to_the_last_year_both_companies_reported(service):
    q = "Who has the highest operating margin, Meta or Alphabet, for the latest fiscal year?"
    record, _ = asyncio.run(service.compare(ComparisonRequest(question=q, as_of="2026-02-01T23:59:00Z")))
    assert record.status == "answered"
    assert {str(w.quarter_ends[-1]) for w in record.windows} == {"2024-12-31"}
    assert [w.issuer_id for w in record.windows if w.newer_quarter_excluded] == ["META"]


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("Compare R&D intensity and inventory turnover for Meta and Walmart", "insufficient"),
        ("Compare operating margin and inventory turnover for Microsoft and Alphabet", "descriptive"),
    ],
)
def test_companies_need_a_measure_in_common(service, question, kind):
    record, _ = asyncio.run(service.compare(ComparisonRequest(question=question, as_of="2026-12-27T23:59:00Z")))
    assert record.status == "partial"
    assert (record.conclusion.kind, record.conclusion.strength) == (kind, "partial")


_HEADLINES = {
    "company name": "Microsoft (MSFT) leads. Meta's operating margin is 47.10%.",
    "other company first": "Meta leads ahead of Microsoft (MSFT) with 47.10%.",
    "figure first": "At 32.86%, Microsoft (MSFT) leads.",
}


def _tamper(draft, field):
    conclusion, rank = draft.conclusion, draft.rankings[0]
    leader, other = (r.issuer_id for r in rank.rows[:2])
    if field == "leader":
        text = conclusion.headline.replace(f"({leader}) leads", f"({other}) leads")
        return replace(draft, conclusion=conclusion.model_copy(update={"headline": text}))
    if field == "attribution":
        value = conclusion.headline.split(leader + " ")[1].split(" versus")[0]
        text = f"{display_name(leader)} leads. {other}'s operating margin is {value}."
        return replace(draft, conclusion=conclusion.model_copy(update={"headline": text}))
    if field in _HEADLINES:
        return replace(draft, conclusion=conclusion.model_copy(update={"headline": _HEADLINES[field]}))
    if field == "lowest":
        text = conclusion.headline.replace("Highest", "Lowest")
        return replace(draft, conclusion=conclusion.model_copy(update={"headline": text}))
    if field == "definition":
        return replace(draft, rankings=[rank.model_copy(update={"definition": "Lowest net margin."})])
    if field in {"bare flag", "average flag"}:
        flag = "Fabricated 987654 bps" if field == "bare flag" else "five_point"
        cell = draft.cells[0].model_copy(update={"flags": [flag]})
        return replace(draft, cells=[cell, *draft.cells[1:]])
    if field == "glued":
        rows = [r.model_copy(update={"reason": "Fabricated USD987654 million."}) for r in rank.rows]
        return replace(draft, rankings=[rank.model_copy(update={"rows": rows})])
    if field == "reason":
        rows = [r.model_copy(update={"reason": "Fabricated 987654 bps."}) for r in rank.rows]
        return replace(draft, rankings=[rank.model_copy(update={"rows": rows})])
    if field == "url":
        cards = {k: f.model_copy(update={"url": "https://invalid.example/x"}) for k, f in draft.facts.items()}
        return replace(draft, facts=cards)
    if field == "label":
        key = next(k for k, n in draft.nodes.items() if n.op != "fact")
        node = draft.nodes[key].model_copy(update={"label": "Fabricated 987654 bps"})
        return replace(draft, nodes=draft.nodes | {key: node})
    gap = Gap(code="NOT_REPORTED", concept="revenue", period_end=draft.cells[0].end, detail="Fabricated 987654 bps.")
    if field == "concept":
        gap = gap.model_copy(update={"detail": "None.", "concept": "987654 bps"})
    if field == "flag":
        gap = gap.model_copy(update={"detail": "None."})
    cell = draft.cells[0].model_copy(update={"status": "gap", "value": None, "node_id": None, "gap": gap})
    if field == "flag":
        cell = cell.model_copy(update={"flags": [f"per_week_growth:{draft.cells[1].node_id}"]})
    return replace(draft, cells=[cell, *draft.cells[1:]])


@pytest.mark.parametrize(
    "field",
    [
        *["leader", "attribution", "reason", "url", "label", "gap", "flag"],
        *["lowest", "definition", "bare flag", "average flag", "glued", "concept", *_HEADLINES],
    ],
)
def test_published_text_and_links_are_verified(service, monkeypatch, field):
    original = workflow.challenge
    monkeypatch.setattr(workflow, "challenge", lambda *args: _tamper(original(*args), field))
    q = "Who had the highest operating margin, Meta, Microsoft or Alphabet?"
    record, _ = asyncio.run(service.compare(ComparisonRequest(question=q, as_of="2026-12-27T23:59:00Z")))
    assert record.status == "abstain"
    assert "987654" not in record.model_dump_json()
    assert "invalid.example" not in record.model_dump_json()


def test_an_excluded_company_does_not_excuse_an_old_fiscal_year(service, monkeypatch):
    """Microsoft's June year end cannot explain why the other two would be read a year late."""
    q = "Who has the highest operating margin, Meta, Alphabet or Microsoft, for the latest fiscal year?"
    ask = ComparisonRequest(question=q, as_of="2026-12-27T23:59:00Z")
    record, _ = asyncio.run(service.compare(ask))
    assert record.status == "partial"
    assert [f.issuer_id for f in record.failures] == ["MSFT"]
    original = comparison_service.align

    def late(panels, as_of, window):
        result = original(panels, as_of, window)
        for key, chosen in result.windows.items():
            spans = panels[key].window("revenue", chosen.quarter_ends[-5], window.quarters)
            result.windows[key] = chosen.model_copy(
                update={
                    "quarter_ends": [s.end for s in spans],
                    "weeks": [((s.end - s.start).days + 4) // 7 for s in spans],
                    "newer_quarter_excluded": chosen.quarter_ends[-1],
                }
            )
        return result

    monkeypatch.setattr(comparison_service, "align", late)
    record, _ = asyncio.run(service.compare(ask))
    assert record.status == "abstain"
    assert [c.check for c in record.checks if c.status == "fail"] == ["alignment"]


@pytest.mark.parametrize(
    ("question", "as_of"),
    [
        ("Compare capital expenditure for Nvidia and Costco", "2021-08-22"),
        ("Compare free cash flow for Nvidia and Apple over the last four quarters", "2024-03-03"),
    ],
)
def test_a_single_quarter_does_not_make_a_trailing_comparison(service, question, as_of):
    record, _ = asyncio.run(service.compare(ComparisonRequest(question=question, as_of=as_of + "T23:59:00Z")))
    assert (record.status, record.conclusion.kind) == ("partial", "insufficient")


@pytest.mark.parametrize(
    "question",
    [
        "Who has the lowest operating margin, Costco or Walmart?",
        "Compare revenue for Costco and Walmart",
        "Explain the difference in operating margin between Costco and Walmart",
    ],
)
def test_a_company_without_a_ticker_can_be_compared(tmp_path, monkeypatch, question):
    """EDGAR ingestion names it by its SEC number, whose digits are not a figure."""
    service = ComparisonService(tmp_path)
    original = service.store.entities

    def untitled(*args):
        return [
            e.model_copy(update={"issuer_id": f"CIK{e.cik:010}", "tickers": [], "aliases": ["Costco"]})
            if e.issuer_id == "COST"
            else e
            for e in original(*args)
        ]

    monkeypatch.setattr(service.store, "entities", untitled)
    record, _ = asyncio.run(service.compare(ComparisonRequest(question=question, as_of="2026-12-27T23:59:00Z")))
    assert record.status == "answered"
    assert "CIK0000909832" in record.intent.issuers
    service.store.close()


def test_a_failed_condition_is_decided_before_a_missing_one(service):
    q = "Who improved net margin the most while increasing capex over the {}, Walmart, Alphabet or Nvidia?"
    outcomes = []
    for period in ["last eight quarters", "latest fiscal year"]:
        ask = ComparisonRequest(question=q.format(period), as_of="2020-10-18T23:59:00Z")
        record, _ = asyncio.run(service.compare(ask))
        assert not [c for c in record.checks if c.status == "fail"]
        outcomes.append((record.conclusion.kind, record.conclusion.leader))
    assert outcomes == [("none_qualifies", None), ("leader", "WMT")]


def test_weekly_amount_cannot_replace_a_trailing_amount(service, monkeypatch):
    original = workflow.challenge

    def swap(*args):
        draft = original(*args)
        cell = next(c for c in draft.cells if c.issuer_id == "AAPL" and c.basis == "ttm")
        graph = NodeBuilder()
        graph.nodes.update(draft.nodes)
        key = graph.combine("scale", [cell.node_id], "Revenue", "USD", cell.start, cell.end)
        weekly = cell.model_copy(update={"node_id": key, "value": graph.nodes[key].value})
        return replace(draft, cells=[weekly if c == cell else c for c in draft.cells], nodes=graph.nodes)

    monkeypatch.setattr(workflow, "challenge", swap)
    q = "Compare revenue for Apple and Costco"
    record, _ = asyncio.run(service.compare(ComparisonRequest(question=q, as_of="2026-12-27T23:59:00Z")))
    assert record.status == "abstain"
