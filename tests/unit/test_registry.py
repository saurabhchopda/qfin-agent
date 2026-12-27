import json

import pytest

from qfin_agent.financials.registry import METRICS, RegistryError, load_concepts, load_glossary


def test_registry_is_closed(tmp_path):
    concepts = load_concepts()
    assert len(METRICS) == 14
    assert load_glossary().metrics.keys() == METRICS.keys()
    for metric in METRICS.values():
        assert set(metric.inputs) <= concepts.concepts.keys()
    local = tmp_path / "local.json"
    local.write_text(json.dumps({"concepts": [{"id": "revenue", "tags": ["NewSales"]}]}))
    extended = load_concepts(local)
    assert extended.sha256 != concepts.sha256
    assert extended.concepts["revenue"].tags == [*concepts.concepts["revenue"].tags, "NewSales"]
    for bad in ({"tags": ["Revenues"]}, {"tags": ["GrossProfit"]}, {"tags": []}, {"kind": "instant", "tags": ["New"]}):
        local.write_text(json.dumps({"concepts": [{"id": "revenue", **bad}]}))
        with pytest.raises(RegistryError, match="revenue"):
            load_concepts(local)
