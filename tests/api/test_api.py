"""The HTTP layer: same answers as the CLI, bounded inputs, short errors and a pinned contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from qfin_agent.api import MAX_BODY_BYTES, contract, create_app
from qfin_agent.cli import main
from qfin_agent.demo import PORTFOLIO, Demo, SimulatedOutage
from qfin_agent.evidence.bundle import bundled_documents

QUESTION = "Did Apple's operating margin improve in the quarter?"
AS_OF = "2023-08-04T10:00:00-04:00"
ASK = {"question": QUESTION, "as_of": AS_OF}
EXPOSURE = {
    "question": "Did Larkfield's operating margin improve in Q2 2025?",
    "as_of": "2025-07-30T16:08:00-04:00",
    "portfolio": PORTFOLIO.model_dump(),
    "portfolio_as_of": "2025-07-30T16:08:00-04:00",
    "proposed_weight": 0.2,
}


@pytest.fixture
def client(tmp_path: Path):
    with TestClient(create_app(tmp_path / "api"), base_url="http://localhost", raise_server_exceptions=False) as client:
        yield client


def test_api_and_cli_return_the_same_records(client: TestClient, tmp_path: Path, capsys) -> None:
    where = ["--workspace", str(tmp_path / "cli"), "--json"]
    portfolio = tmp_path / "portfolio.json"
    portfolio.write_text(PORTFOLIO.model_dump_json())

    def cli(*arguments: str) -> dict:
        capsys.readouterr()  # Drop the API's own log lines.
        assert main([*arguments, *where]) == 0
        return json.loads(capsys.readouterr().out)

    fresh = client.post("/v1/runs", json=ASK).json()
    assert fresh["record"]["comparison"]["change_bps"].startswith("29.9795")
    assert {k: fresh[k] for k in ("source", "record")} == cli("ask", QUESTION, "--as-of", AS_OF)

    exposure = client.post("/v1/runs", json=EXPOSURE).json()["record"]
    flags = ["--portfolio", str(portfolio), "--propose-weight", "0.2"]
    assert exposure == cli("ask", EXPOSURE["question"], "--as-of", EXPOSURE["as_of"], *flags)["record"]

    run_id = exposure["run_id"]
    child = client.post(f"/v1/runs/{run_id}/scenarios", json={"max_position_weight": 0.25}).json()["record"]
    assert child == cli("scenario", run_id, "--max-position-weight", "0.25")["record"]
    assert (exposure["policy"]["decision"], child["policy"]["decision"]) == ("block", "approve")
    assert client.get(f"/v1/runs/{run_id}").json()["record"] == cli("show", run_id)["record"]


def test_timing_and_trace_stay_out_of_the_record(client: TestClient) -> None:
    first, second = client.post("/v1/runs", json=ASK), client.post("/v1/runs", json=ASK)
    assert first.json()["record"] == second.json()["record"]
    traces = [r.headers["x-trace-id"] for r in (first, second)]
    assert traces == [r.json()["timing"]["trace_id"] for r in (first, second)]
    assert traces[0] != traces[1]
    assert "trace_id" not in json.dumps(first.json()["record"])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"question": "x" * 501}, "question"),
        ({"as_of": "2023-08-04T10:00:00"}, "timezone"),
        ({"as_of": "0001-01-01T00:00:00+14:00"}, "year"),
        ({"proposed_weight": 1.5}, "proposed_weight"),
        ({"proposed_weight": -3.0}, "proposed_weight"),
        ({"policy": {"max_position_weight": 2}}, "max_position_weight"),
        ({"portfolio": PORTFOLIO.model_dump()}, "go together"),
        ({"leverage": 3}, "leverage"),
        ({"commentary": "model"}, "no provider"),
    ],
)
def test_bad_requests_name_the_problem(client: TestClient, change: dict, message: str) -> None:
    response = client.post("/v1/runs", json={**ASK, **change})
    assert response.status_code == 422
    body = response.json()
    assert message in body["message"]
    assert body["trace_id"] == response.headers["x-trace-id"]


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_numbers_that_are_not_finite_are_refused(client: TestClient, number: str) -> None:
    body = json.dumps(ASK)[:-1] + f', "proposed_weight": {number}}}'
    response = client.post("/v1/runs", content=body, headers={"content-type": "application/json"})
    assert (response.status_code, response.json()["code"]) == (422, "invalid_request")


def test_large_bodies_are_refused_with_and_without_a_declared_length(client: TestClient) -> None:
    body = json.dumps({**ASK, "issuer": "x" * MAX_BODY_BYTES}).encode()

    def chunks():
        yield from (body[i : i + 8192] for i in range(0, len(body), 8192))

    for content in (body, chunks()):
        response = client.post("/v1/runs", content=content, headers={"content-type": "application/json"})
        assert (response.status_code, response.json()["code"]) == (413, "body_too_large")


@pytest.mark.parametrize(
    "run_id", ["run-0000000000000000", "nope", "..%2F..%2Fetc%2Fpasswd", "run-..%2F..%2F..%2Fetcxx"]
)
def test_unknown_or_hostile_run_ids_are_not_found(client: TestClient, run_id: str) -> None:
    assert client.get(f"/v1/runs/{run_id}").status_code == 404


def test_a_run_id_cannot_leave_the_run_folder(tmp_path: Path) -> None:
    demo = Demo(tmp_path)
    source = tmp_path / "runs" / demo.ask("group", "label", **ASK).run_id
    (tmp_path / "runs" / "run-ab").mkdir()
    source.rename(tmp_path / "outside")
    run_id = "run-ab/../../outside"  # As long as a real ID, and it does reach a valid record.
    assert (tmp_path / "runs" / run_id / "record.json").exists()
    with pytest.raises(KeyError):
        demo.runs.load(run_id)


def test_other_host_names_and_other_sites_are_refused(client: TestClient) -> None:
    assert client.get("/health", headers={"host": "attacker.example"}).status_code == 400
    # A page on another site can only send this without permission from the browser.
    assert client.post("/v1/runs", content=json.dumps(ASK), headers={"content-type": "text/plain"}).status_code == 422
    assert "access-control-allow-origin" not in client.post("/v1/runs", json=ASK).headers


def test_a_crash_is_short_and_traceable(client: TestClient, monkeypatch, capsys) -> None:
    async def crash(_request):
        raise RuntimeError("secret-detail")

    monkeypatch.setattr(client.app.state.service, "analyze", crash)
    response = client.post("/v1/runs", json=ASK)
    assert (response.status_code, response.json()["code"]) == (500, "internal")
    logged = capsys.readouterr()
    assert "secret-detail" not in response.text + logged.out + logged.err


def test_provider_failure_is_visible_and_leaves_the_facts_alone(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path, SimulatedOutage()), base_url="http://localhost") as client:
        assert client.get("/health").json()["language_model"] == "simulated-outage"
        plain = client.post("/v1/runs", json=ASK).json()["record"]
        failed = client.post("/v1/runs", json={**ASK, "commentary": "model"}).json()["record"]
    assert failed["commentary"]["status"] == "provider_failed"
    assert failed["commentary"]["call"]["attempts"] == 2
    assert failed["comparison"] == plain["comparison"]


def test_page_shows_stored_runs(client: TestClient) -> None:
    client.post("/v1/runs", json=ASK)
    page = client.get("/archive")
    assert page.headers["content-type"].startswith("text/html")
    assert "improved by 29.98 basis points" in page.text


def test_published_contract_is_current() -> None:
    published = Path(__file__).resolve().parents[2] / "docs" / "openapi.json"
    assert contract() == published.read_text("utf-8"), (
        "The API or run record changed. If that is intended, bump SCHEMA_VERSION for a breaking change and run: "
        "uv run python -m qfin_agent.api > docs/openapi.json"
    )


def test_every_citation_in_the_demo_opens_its_source(tmp_path: Path) -> None:
    demo = Demo(tmp_path)
    demo.run()
    documents = {d.doc_id: d for d in bundled_documents()}
    checked = 0
    for run in demo.records:
        cards = {c.doc_id: c for c in run.evidence}
        assert all(c.available_at and c.available_at <= run.request.as_of for c in cards.values())
        for comparison in filter(None, [run.comparison, *run.competing]):
            for operand in comparison.operands:
                source = next(f for f in documents[operand.doc_id].facts if f.fact_id == operand.fact_id)
                assert (source.value, source.period_end) == (operand.value, operand.period_end)
                assert operand.doc_id in cards
                checked += 1
        for passage in run.narrative.passages if run.narrative else []:
            assert passage.text in {p.text for p in documents[passage.doc_id].passages}
            assert passage.doc_id in cards
            checked += 1
    assert checked > 50
