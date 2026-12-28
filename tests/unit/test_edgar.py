import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from qfin_agent.financials.edgar import ArchiveClient, DataClient, filing_index, parse_companyfacts, release_time
from qfin_agent.sec import SecError

FIXTURES = Path(__file__).parents[1] / "fixtures/sec"


@pytest.mark.parametrize(
    ("accepted", "expected"),
    [
        ("2024-02-16T22:30:00Z", "2024-02-16T22:30:00Z"),
        ("2024-02-16T22:30:01Z", "2024-02-20T11:00:00Z"),
        ("2024-03-08T22:31:00Z", "2024-03-11T10:00:00Z"),
        ("2024-11-01T21:31:00Z", "2024-11-04T11:00:00Z"),
        ("2024-11-27T22:31:00Z", "2024-11-29T11:00:00Z"),
        ("2024-05-24T23:00:00Z", "2024-05-28T10:00:00Z"),
        ("2021-12-30T23:00:00Z", "2022-01-03T11:00:00Z"),
        ("2021-07-02T22:00:00Z", "2021-07-06T10:00:00Z"),
        ("2020-06-18T22:00:00Z", "2020-06-19T10:00:00Z"),
        ("2021-06-17T22:00:00Z", "2021-06-21T10:00:00Z"),
        ("2024-12-25T16:00:00Z", "2024-12-26T11:00:00Z"),
    ],
)
def test_release(accepted, expected):
    assert release_time(datetime.fromisoformat(accepted)) == datetime.fromisoformat(expected)


def index(tmp_path, cik=17):
    def respond(request):
        name = "older" if "-submissions-" in request.url.path else "submissions"
        return httpx.Response(200, content=(FIXTURES / f"{name}.json").read_bytes())

    sec = DataClient(
        "synthetic", tmp_path, client=httpx.Client(transport=httpx.MockTransport(respond)), sleep=lambda _: None
    )
    return filing_index(sec, cik)


def test_index_flat_file_and_filters(tmp_path):
    entity, filings, sources = index(tmp_path)
    assert entity.template == "financial"
    assert "Prior Name" in entity.aliases
    assert [f.form for f in filings] == ["10-Q/A", "8-K", "10-QT", "10-K/A"]
    assert len(sources) == 2
    with pytest.raises(SecError, match="CIK"):
        index(tmp_path, 20)


def test_exact_conflicts_orphans_and_units(tmp_path):
    _, refs, _ = index(tmp_path)
    row = {"accn": "amended", "form": "10-Q/A", "end": "2023-03-31", "val": 3.17}
    units = {"USD": [row, row, row | {"val": 4}, row | {"accn": "missing"}], "EUR": [row | {"val": 1}]}
    body = json.dumps({"cik": 17, "facts": {"us-gaap": {"InventoryNet": {"units": units}}}})
    tags = frozenset(["InventoryNet"])
    parsed = parse_companyfacts(body, 17, {f.accession: f for f in refs}, tags)
    assert [f.value for f in parsed.facts] == [Decimal("3.17"), 4]
    assert parsed.orphans == 1
    assert parsed.findings[0].code == "orphan_accession"
    with pytest.raises(SecError, match="CIK"):
        parse_companyfacts(body, 18, {}, tags)
    with pytest.raises(SecError, match="Malformed"):
        parse_companyfacts("[]x", 17, {}, tags)


def test_archive_fixed_host_stops_on_refusal(tmp_path):
    requests = []

    def refused(request):
        requests.append(request)
        return httpx.Response(403)

    client = ArchiveClient(
        "synthetic", tmp_path, client=httpx.Client(transport=httpx.MockTransport(refused)), sleep=lambda _: None
    )
    with pytest.raises(SecError, match="path"):
        client.get("//example.invalid")
    with pytest.raises(SecError, match="contact"):
        client.get("/Archives/edgar/data/17/123/one.htm")
    assert len(requests) == 1
    assert requests[0].url.host == "www.sec.gov"
