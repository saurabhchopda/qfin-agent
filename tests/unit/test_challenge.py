import json
from pathlib import Path

import pytest

from qfin_agent.comparison.alignment import Coverage, align, plan
from qfin_agent.comparison.challenge import challenge
from qfin_agent.comparison.engine import build_draft, issuer_result
from qfin_agent.comparison.intent import ComparisonRequest, interpret
from qfin_agent.financials.bundle import load_snapshot
from qfin_agent.financials.panel import FinancialPanel
from qfin_agent.financials.registry import load_concepts, load_glossary
from qfin_agent.financials.store import FinancialStore

DEV = Path("evals/v04/dev")


@pytest.mark.parametrize("index", [1, 12, 25, 31])
def test_key_qualifications(index):
    question = json.loads((DEV / "questions.jsonl").read_text().splitlines()[index - 1])
    key = json.loads((DEV / "labels.jsonl").read_text().splitlines()[index - 1])
    request = ComparisonRequest.model_validate({k: question[k] for k in ("question", "as_of")})
    store = FinancialStore()
    load_snapshot(store)
    intent = interpret(request, store.entities(), load_glossary())
    concepts = load_concepts()
    panels = {
        e.issuer_id: FinancialPanel.load(store, e, request.as_of, concepts)
        for e in store.entities()
        if e.issuer_id in intent.issuers
    }
    spec = plan(
        intent, align(panels, request.as_of, intent.window), Coverage(request.as_of, store.watermark(), concepts.sha256)
    )
    results = {k: issuer_result(p, spec) for k, p in panels.items()}
    draft = challenge(spec, build_draft(spec, results), results)
    assert set(key["must_disclose"]) - {"unequal_weeks"} <= {c.test for c in draft.challenges}
    assert draft.conclusion.leader == key["leader"]
    assert len(draft.challenges) >= key.get("minimum_challenges", 0)
    if key["strength"]:
        assert draft.conclusion.strength == key["strength"]
    if "endpoint_definition" in key["must_disclose"]:
        assert key["sensitivities"]["endpoint_leader"] in draft.conclusion.detail
    store.close()


def test_checks_react_to_different_evidence():
    from dataclasses import replace
    from decimal import Decimal

    from qfin_agent.financials.contracts import Finding, Gap

    item = json.loads((DEV / "questions.jsonl").read_text().splitlines()[0])
    request = ComparisonRequest(question=item["question"], as_of=item["as_of"])
    store = FinancialStore()
    load_snapshot(store)
    intent = interpret(request, store.entities(), load_glossary())
    concepts = load_concepts()
    panels = {
        e.issuer_id: FinancialPanel.load(store, e, request.as_of, concepts)
        for e in store.entities()
        if e.issuer_id in intent.issuers
    }
    pinned = plan(
        intent, align(panels, request.as_of, intent.window), Coverage(request.as_of, store.watermark(), concepts.sha256)
    )
    results = {k: issuer_result(p, pinned) for k, p in panels.items()}
    draft = build_draft(pinned, results)
    key = draft.conclusion.leader
    level = next(
        c for c in draft.cells if c.issuer_id == key and c.basis == "ttm" and c.metric_id == "operating_margin"
    )

    def gap(code):
        return level.model_copy(
            update={
                "cell_id": code,
                "status": "gap",
                "node_id": None,
                "value": None,
                "gap": Gap(code=code, concept="revenue", period_end=level.end, detail="A positive base is required."),
            }
        )

    additions = [
        gap("REVENUE_DEFINITION"),
        gap("NOT_MEANINGFUL"),
        level.model_copy(
            update={
                "metric_id": "cash_conversion",
                "cell_id": "low",
                "value": Decimal("0.5"),
                "flags": ["EXTRA_WEEK", "restated"],
            }
        ),
    ]
    fault = replace(
        draft,
        cells=[c.model_copy(update={"value": Decimal("-1")}) if c.basis == "yoy" else c for c in draft.cells]
        + additions,
        bridges=[
            draft.bridges[0].model_copy(update={"complete": False, "other_bps": Decimal(20), "total_bps": Decimal(1)})
        ],
    )
    codes = {
        "denominator",
        "revenue_definition",
        "non_operating_income",
        "extra_week",
        "restated_input",
        "unmapped_item",
        "newer_release",
        "same_quarter_breadth",
        "single_source_step",
    }
    assert not codes.intersection(c.test for c in challenge(pinned, draft, results).challenges)
    results[key] = replace(
        results[key],
        findings=[Finding(cik=panels[key].entity.cik, code="newer_release", severity="warn", detail="release")],
    )
    assert codes <= {c.test for c in challenge(pinned, fault, results).challenges}
    store.close()
