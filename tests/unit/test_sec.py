"""SEC refresh against a trimmed copy of real responses. No live requests."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from qfin_agent.config import Settings
from qfin_agent.evidence.bundle import bundled_documents
from qfin_agent.sec import SecClient, SecError, first_usable, refresh_filing

FIXTURE = json.loads((Path(__file__).parent / "sec_aapl_trimmed.json").read_text())
ACCESSION = "0000320193-23-000077"


class Server:
    def __init__(self, *statuses: int):
        self.statuses, self.requests = list(statuses), []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status = self.statuses.pop(0) if self.statuses else 200
        body = FIXTURE["facts"] if "companyfacts" in request.url.path else FIXTURE["submissions"]
        return httpx.Response(status, json=body if status == 200 else {})


def client(tmp_path: Path, server: Server, agent: str | None = "Example Research contact@example.com") -> SecClient:
    return SecClient(agent, tmp_path, client=httpx.Client(transport=httpx.MockTransport(server)), sleep=lambda _: None)


def test_parsed_filing_matches_the_bundled_statement(tmp_path: Path) -> None:
    server = Server()
    parsed = refresh_filing(client(tmp_path, server), "AAPL", "320193", ACCESSION)
    bundled = next(d for d in bundled_documents() if d.accession == ACCESSION)

    def cells(doc):
        return {(f.concept, f.months, f.period_end): f.amount for f in doc.facts}

    assert cells(parsed) == cells(bundled)
    assert len(parsed.facts) == 16
    assert (parsed.published_at, parsed.available_at) == (bundled.published_at, bundled.available_at)
    assert (parsed.fiscal_year, parsed.fiscal_quarter) == (2023, 3)
    assert parsed.extraction == "parsed_sec_api"
    assert parsed.source_sha256
    assert parsed.retrieved_at > parsed.available_at
    assert {r.headers["User-Agent"] for r in server.requests} == {"Example Research contact@example.com"}


def test_second_refresh_uses_the_cache(tmp_path: Path) -> None:
    server = Server()
    sec = client(tmp_path, server)
    first = refresh_filing(sec, "AAPL", "320193", ACCESSION)
    assert refresh_filing(sec, "AAPL", "320193", ACCESSION) == first
    assert len(server.requests) == 2


def test_retries_are_bounded(tmp_path: Path) -> None:
    recovering = Server(503, 429, 200)
    client(tmp_path / "a", recovering).get("/submissions/x.json")
    assert len(recovering.requests) == 3
    failing = Server(*[503] * 10)
    with pytest.raises(SecError, match="HTTP 503"):
        client(tmp_path / "b", failing).get("/submissions/x.json")
    assert len(failing.requests) == 3
    refused = Server(403, 200)
    with pytest.raises(SecError, match="SEC_USER_AGENT"):
        client(tmp_path / "c", refused).get("/submissions/x.json")
    assert len(refused.requests) == 1


def test_an_undeclared_client_is_not_allowed_to_start(tmp_path: Path) -> None:
    for agent in (None, "", "  "):
        with pytest.raises(SecError, match="SEC_USER_AGENT"):
            client(tmp_path, Server(), agent)


def test_unknown_accession_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(SecError, match="not in"):
        refresh_filing(client(tmp_path, Server()), "AAPL", "320193", "0000000000-00-000000")


@pytest.mark.parametrize(
    ("accepted", "usable"),
    [
        ("2023-08-03T22:04:43", "2023-08-04T10:00:00"),  # Thursday 18:04, released Friday 06:00.
        ("2023-08-03T21:30:00", "2023-08-03T21:30:00"),  # 17:30 exactly is the same day.
        ("2023-08-04T21:31:00", "2023-08-07T10:00:00"),  # Friday evening waits for Monday.
        ("2023-12-01T22:31:00", "2023-12-04T11:00:00"),  # Winter time.
    ],
)
def test_after_hours_release_rule(accepted: str, usable: str) -> None:
    result = first_usable(datetime.fromisoformat(accepted).replace(tzinfo=UTC))
    assert result == datetime.fromisoformat(usable).replace(tzinfo=UTC)


def test_values_are_exact(tmp_path: Path) -> None:
    doc = refresh_filing(client(tmp_path, Server()), "AAPL", "320193", ACCESSION)
    assert all(f.value == Decimal(int(f.value)) for f in doc.facts)


def test_refresh_command_checks_a_stored_filing_against_sec(tmp_path: Path, monkeypatch, capsys) -> None:
    from qfin_agent import cli, sec

    altered = json.loads(json.dumps(FIXTURE["facts"]))
    row = next(r for r in altered["facts"]["us-gaap"]["OperatingIncomeLoss"]["units"]["USD"] if r["accn"] == ACCESSION)
    row["val"] += 1_000_000
    command = ["refresh", "AAPL", "--accession", ACCESSION, "--workspace"]
    build = httpx.Client
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(SEC_USER_AGENT="Example contact@example.com"))
    for name, facts, status, said in (("same", FIXTURE["facts"], 0, "16 of 16"), ("off", altered, 1, "15 of 16")):
        server = Server()
        fixture = {**FIXTURE, "facts": facts}

        def respond(request: httpx.Request, server=server, fixture=fixture) -> httpx.Response:
            server(request)
            return httpx.Response(200, json=fixture["facts" if "companyfacts" in request.url.path else "submissions"])

        real = build(transport=httpx.MockTransport(respond))
        monkeypatch.setattr(sec.httpx, "Client", lambda real=real, **_: real)
        assert cli.main([*command, str(tmp_path / name)]) == status
        assert said in capsys.readouterr().out


def test_refresh_command_needs_a_declared_client(tmp_path: Path, monkeypatch, capsys) -> None:
    from qfin_agent import cli

    monkeypatch.setattr(cli, "get_settings", lambda: Settings(SEC_USER_AGENT=None))
    assert cli.main(["refresh", "AAPL", "--accession", ACCESSION, "--workspace", str(tmp_path)]) == 2
    assert "SEC_USER_AGENT" in capsys.readouterr().err
