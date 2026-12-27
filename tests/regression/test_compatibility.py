"""Compatibility with the artifacts and evidence written by earlier versions."""

import asyncio
from pathlib import Path

import pytest

import qfin_agent
from qfin_agent.evals.investigation import evaluate
from qfin_agent.runs import InvestigationRequest, RunRecord, RunStore
from qfin_agent.workspace import open_store

RECORD = Path(__file__).parents[1] / "e2e" / "record_v03.json"


def test_v03_record_loads_and_round_trips(tmp_path: Path) -> None:
    body = RECORD.read_bytes()
    record = RunRecord.model_validate_json(body)
    assert record.versions.code == "0.3.0"
    assert isinstance(record.request, InvestigationRequest)
    assert record.investigation
    store = RunStore(tmp_path)
    assert (store.save(record) / "record.json").read_bytes() == body
    assert store.load(record.run_id) == record


def test_v03_study_ignores_package_version(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qfin_agent, "__version__", "9.9.9")
    assert asyncio.run(evaluate(check=True))["code"] == "0.3.0"


def test_existing_workspace_opens(tmp_path: Path) -> None:
    record = RunRecord.model_validate_json(RECORD.read_bytes())
    issuer = record.interpretation.issuer
    assert issuer
    first = open_store(tmp_path)
    view = first.view(issuer, record.request.as_of)
    first.close()
    second = open_store(tmp_path)
    assert view.documents
    assert second.view(issuer, record.request.as_of) == view
    second.close()
