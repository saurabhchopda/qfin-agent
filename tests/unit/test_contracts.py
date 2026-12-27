"""The publication boundary rejects damaged records even on playback."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from qfin_agent.comparison.contracts import ComparisonRecord
from qfin_agent.financials.contracts import node_id

FIXTURE = Path(__file__).parents[1] / "fixtures" / "comparison_record.json"


def test_decimal_and_stable_round_trip():
    data = FIXTURE.read_text()
    r = ComparisonRecord.model_validate_json(data)
    assert r.model_dump_json(indent=2) + "\n" == data
    assert isinstance(json.loads(data)["cells"][0]["value"], str)
    leaf = next(n for n in r.nodes.values() if n.fact_id)
    assert node_id("fact", [], leaf.value, leaf.unit, leaf.start, leaf.end, "other") != leaf.node_id


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "gap",
        "cycle",
        "leaf",
        "unknown",
        "late",
        "late_passage",
        "uncited",
        "withdrawn",
        "failed",
        "missing",
        "leader",
        "kind",
        "passage",
        "version",
        "ranking",
        "bridge",
        "challenge",
    ],
)
def test_publication_guards(fault):
    r = json.loads(FIXTURE.read_bytes())
    cell = r["cells"][0]
    claim = r["claims"][0]
    match fault:
        case "duplicate":
            r["cells"].append(cell)
        case "gap":
            r["cells"][-1]["value"] = "0"
        case "cycle":
            r["nodes"][cell["node_id"]]["inputs"] = [cell["node_id"]]
        case "leaf":
            r["facts"].popitem()
        case "unknown":
            cell["node_id"] = "none"
        case "late":
            next(iter(r["facts"].values()))["available_at"] = "2050-01-01T00:00:00Z"
        case "late_passage":
            next(iter(r["passages"].values()))["available_at"] = "2050-01-01T00:00:00Z"
        case "uncited":
            claim.update(cell_ids=[], passage_ids=[])
        case "withdrawn":
            claim.update(status="withdrawn", text=r["conclusion"]["headline"])
        case "failed":
            r["checks"][0]["status"] = "fail"
        case "missing":
            r["checks"].pop()
        case "leader":
            r["conclusion"]["leader"] = "PINE"
        case "kind":
            r["conclusion"]["kind"] = "tie"
        case "passage":
            claim["passage_ids"] = ["unknown"]
        case "version":
            r["versions"]["record_schema"] = "unknown"
        case "ranking":
            r["rankings"][0]["rows"][0]["cell_id"] = "other"
        case "bridge":
            r["bridges"][0]["total_node_id"] = "other"
        case "challenge":
            r["challenges"][0]["cell_ids"] = ["unknown"]
    with pytest.raises(ValidationError):
        ComparisonRecord.model_validate(r)
