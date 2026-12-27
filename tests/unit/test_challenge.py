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
