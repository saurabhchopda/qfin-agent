"""The v0.3 study compares the same cases, independently of model availability."""

from __future__ import annotations

import asyncio
import json
import shutil
from decimal import Decimal
from pathlib import Path

import pytest

from qfin_agent.evals.investigation import SYSTEMS, Label, _request, _store, evaluate, score
from qfin_agent.service import AnalystService

DATA = Path(__file__).resolve().parents[2] / "evals" / "v03"


def _outcomes(folder: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, (folder / "cases.jsonl").read_text("utf-8").splitlines())}


def test_paired_replay_checks_quality_and_repairs(tmp_path: Path) -> None:
    summary = asyncio.run(evaluate(check=True, output=tmp_path, data=DATA))
    rows = _outcomes(tmp_path)
    assert len(rows) == len({r["question"] for r in rows.values()}) >= 20
    assert summary["answerable"] + summary["unsupported"] == len(rows)
    for system in SYSTEMS:
        result = summary["systems"][system]
        assert result["provider_attempts"] == 0
        assert result["execution_modes"] == {"offline": len(rows)}
        assert all(r[system]["answerable"] == r["full"]["answerable"] for r in rows.values())
        assert summary["median_ms"][system] >= 0
    assert summary["harmful_revisions"] == []
    assert {"segment", "opposite-segment"} <= set(summary["successful_repairs"])
    for key in summary["successful_repairs"]:
        row = rows[key]
        assert not row["no_feedback"]["correct"]
        assert row["full"]["correct"]
        assert any(c["accepted"] and c["before"] != c["after"] for c in row["full"]["changes"])
    assert rows["flagship"]["full"]["correct"]
    assert rows["injection"]["full"]["policy"] == "block"
    assert rows["conflict"]["full"]["policy"] == "review"
    assert all(not r["full"]["false_assertions"] for r in rows.values())
    assert all(not r["no_feedback"]["false_assertions"] for r in rows.values())
    assert summary["systems"]["full"]["correct_abstentions"] == summary["unsupported"]


def test_label_changes_do_not_change_the_observation(tmp_path: Path) -> None:
    data = tmp_path / "data"
    shutil.copytree(DATA, data)
    key = data / "labels.json"
    labels = json.loads(key.read_text())
    labels["labels"]["decline"]["bps"] = {"3": "-29.98"}
    key.write_text(json.dumps(labels))
    output = tmp_path / "changed"
    asyncio.run(evaluate(data=data, case_id="decline", output=output))
    row = _outcomes(output)["decline"]
    for system in SYSTEMS:
        assert row[system]["bps"] == {"3": "29.98"}
        assert row[system]["false_assertions"] == ["3m comparison"]
    with pytest.raises(ValueError, match="results changed"):
        asyncio.run(evaluate(data=data, check=True))


def test_false_assertions_are_scored_independently_of_review() -> None:
    case = next(c for c in json.loads((DATA / "questions.json").read_text()) if c["id"] == "segment")
    label = Label.model_validate(json.loads((DATA / "labels.json").read_text())["labels"]["segment"])
    store = _store(DATA)
    try:
        run, _ = asyncio.run(AnalystService(store).analyze(_request(case)))
        assert score(run, label, store)["correct"]
        reversed_ = run.comparison.model_copy(update={"change_bps": Decimal(-200)})
        segment = next(p for p in run.narrative.passages if p.scope == "Services")
        mismatch = run.model_copy(
            update={"comparison": reversed_, "narrative": run.narrative.model_copy(update={"passages": [segment]})}
        )
        result = score(mismatch, label, store)
        assert result["false_assertions"] == ["3m comparison", "unsupported cause"]
        assert result["missing"] == ["cause"]
    finally:
        store.close()


class OfflineFailure:
    model = "scripted-error"

    async def complete(self, system: str, user: str) -> str:
        raise RuntimeError("sensitive exception contents")


def test_provider_outage_cannot_be_counted_as_live_performance(tmp_path: Path) -> None:
    summary = asyncio.run(evaluate(provider=OfflineFailure(), data=DATA, output=tmp_path, case_id="decline"))
    assert summary["request_mode"] == "model"
    assert summary["systems"]["baseline"]["execution_modes"] == {"offline": 1}
    for system in ("no_feedback", "full"):
        result = summary["systems"][system]
        assert result["execution_modes"] == {"fallback": 1}
        assert 0 < result["provider_attempts"] <= summary["limits"]["max_calls"]
        assert result["fallbacks"] > 0
    assert "sensitive exception contents" not in (tmp_path / "cases.jsonl").read_text()
    with pytest.raises(ValueError, match="complete offline"):
        asyncio.run(evaluate(provider=OfflineFailure(), data=DATA, check=True))
    with pytest.raises(ValueError, match="complete offline"):
        asyncio.run(evaluate(case_id="decline", data=DATA, check=True))
    with pytest.raises(ValueError, match="No matching"):
        asyncio.run(evaluate(case_id="absent", data=DATA))
