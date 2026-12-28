import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from qfin_agent.api import create_app
from qfin_agent.comparison.demo import scenarios
from qfin_agent.comparison.report import to_markdown


@pytest.fixture(scope="module")
def app_client(tmp_path_factory):
    app = create_app(tmp_path_factory.mktemp("workspace"))
    with TestClient(app, base_url="http://localhost") as c:
        yield c


@pytest.mark.parametrize("index", range(5))
def test_comparison_roundtrip(app_client, index):
    c = app_client
    body = scenarios()[index].model_dump(mode="json")
    if index == 0:
        body["as_of"] = "2026-12-27"
    response = c.post("/v1/comparisons", json=body)
    assert response.status_code == 200
    record = response.json()["record"]
    assert record["status"] == ("answered" if index < 4 else "abstain")
    assert record["conclusion"]["kind"] == ["leader", "split", "descriptive", "leader", "insufficient"][index]
    key = record["comparison_id"]
    path = f"/v1/comparisons/{key}"
    stored = c.get(path).json()
    assert stored["source"] == "stored_output"
    assert stored["record"] == record
    assert c.get(path + "/report.md").text == to_markdown(c.app.state.comparisons.records.load(key))
    html = c.get(path + "/report.html")
    assert "attachment" in html.headers["content-disposition"]
    assert key in html.text
    assert "script src" not in html.text
    assert not record["orders_placed"]


def test_cursor_and_inventory(app_client):
    c = app_client
    for day in [1, 2, 3]:
        r = c.post("/v1/comparisons", json={"question": "Which one?", "as_of": f"2026-10-0{day}"})
        assert r.status_code == 200
        assert r.json()["record"]["status"] == "clarify"
    path = "/v1/comparisons"
    first = c.get(path + "?limit=2").json()
    more = c.get(path + "?before=" + first[-1]["comparison_id"]).json()
    assert len(first) == 2
    assert first + more == c.get(path).json()
    unknown = c.get(path + "?before=cmp-0123456789abcdef")
    assert (unknown.status_code, unknown.json()["code"]) == (404, "comparison_not_found")
    assert c.get(path + "?limit=0").status_code == 422
    assert c.get(path + "?limit=101").status_code == 422
    for key in ["cmp-invalid", "cmp-" + "0" * 16, ".env"]:
        response = c.get(path + "/" + key)
        assert response.status_code == 404
        assert response.json()["code"] == "comparison_not_found"
    assert len(c.get("/v1/metrics").json()) == 14
    issuers = c.get("/v1/issuers").json()
    assert len(issuers) == 8
    response = c.get("/v1/issuers/" + str(issuers[0]["cik"]) + "/coverage")
    assert len(response.json()["cells"]) == 14
    assert c.get("/v1/runs").json() == []
    assert c.get("/app/cli.py").status_code == 404
    assert "frame-ancestors 'none'" in c.get("/").headers["content-security-policy"]


def test_guard(app_client):
    path = "/v1/comparisons"
    question = scenarios()[0].model_dump(mode="json")
    assert app_client.post(path, json=question, headers={"host": "outside.example"}).status_code == 400
    assert app_client.post(path, json=question, headers={"origin": "https://outside.example"}).status_code == 403
    assert app_client.post(path, json=question, headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert app_client.post(path, json=question | {"as_of": "incorrect"}).status_code == 422
    assert app_client.post(path, json=question | {"max_calls": -1}).status_code == 422
    assert app_client.post(path, json=question | {"question": "x" * 66000}).status_code == 413


def test_two_slots(app_client, monkeypatch):
    c = app_client
    service = c.app.state.comparisons
    original = service.compare
    gate = threading.Barrier(3)
    release = threading.Event()

    async def pause(req):
        await asyncio.to_thread(gate.wait, 10)
        await asyncio.to_thread(release.wait, 10)
        return await original(req)

    monkeypatch.setattr(service, "compare", pause)

    def run():
        return c.post("/v1/comparisons", json={"question": "Which one?", "as_of": "2026-01-01"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(run) for _ in range(2)]
        gate.wait(10)
        try:
            refused = run()
            assert refused.status_code == 429
            assert refused.json()["code"] == "busy"
        finally:
            release.set()
        assert all(f.result().status_code == 200 for f in pending)


def test_calculation_fault_is_not_reported_as_a_missing_record(app_client, monkeypatch):
    async def broken(*_args):
        raise KeyError("internal detail")

    monkeypatch.setattr(app_client.app.state.comparisons, "compare", broken)
    with capture_logs() as logs:
        response = app_client.post("/v1/comparisons", json={"question": "Which one?", "as_of": "2026-10-01"})
    assert response.status_code == 500
    assert [(e["event"], e["error_type"]) for e in logs if e["log_level"] == "error"] == [
        ("request_crashed", "KeyError")
    ]
    assert "internal detail" not in response.text
