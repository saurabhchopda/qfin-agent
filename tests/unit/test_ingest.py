import json
from datetime import datetime
from pathlib import Path

import httpx
import pytest

from qfin_agent.financials.edgar import DataClient
from qfin_agent.financials.ingest import RawClient, ingest_company
from qfin_agent.financials.registry import load_concepts
from qfin_agent.financials.store import FinancialStore
from qfin_agent.sec import SecError

FIXTURES = Path(__file__).parents[1] / "fixtures/sec"


def test_raw_replay_and_findings(tmp_path):
    def respond(request):
        if "companyfacts" in request.url.path:
            row = {"form": "10-Q/A", "accn": "amended", "start": "2023-01-01", "end": "2023-03-31"}
            amounts = {
                "Revenues": 101,
                "SalesRevenueNet": 100,
                "CostsAndExpenses": 77,
                "OperatingIncomeLoss": 23,
                "RegionalExpense": 31,
            }
            gaap = {tag: {"units": {"USD": [row | {"val": v}]}} for tag, v in amounts.items()}
            return httpx.Response(200, json={"cik": 17, "facts": {"us-gaap": gaap}})
        name = "older" if "-submissions-" in request.url.path else "submissions"
        return httpx.Response(200, json=json.loads((FIXTURES / f"{name}.json").read_bytes()))

    client = DataClient(
        "synthetic",
        tmp_path / "cache",
        client=httpx.Client(transport=httpx.MockTransport(respond)),
        sleep=lambda _: None,
    )
    store = FinancialStore()
    concepts = load_concepts()
    raw = tmp_path / "raw"
    first = ingest_company(client, store, raw, 17, concepts)
    assert first.status == "partial"
    assert first.facts_new == 4
    assert store.unmapped_tags(17) == ["RegionalExpense"]
    assert {f.code for f in store.findings(17)} == {"transition", "revenue_definition", "newer_release"}
    assert len(store.panel_rows(17, concepts.tags(), datetime.fromisoformat("2023-06-01T13:00:00Z"))) == 4
    second = ingest_company(RawClient(raw, 17), store, raw, 17, concepts)
    assert second.facts_new == 0
    assert second.facts_unchanged == 4
    assert len(store.findings(17)) == 3
    with pytest.raises(SecError, match="Missing"):
        ingest_company(RawClient(raw, 17), store, raw, 18, concepts)
    assert store.watermark() == 2
