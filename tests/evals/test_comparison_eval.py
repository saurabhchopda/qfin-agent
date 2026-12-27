"""Paired, offline evaluation. Scripted choices are never evidence of model performance."""

import asyncio
import json
import shutil
from collections import Counter
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path

import pytest

from qfin_agent.evals import comparison as study
from qfin_agent.evals.comparison import Observation, Row, Value, score
from qfin_agent.evidence.store import EvidenceStore

KEY = ("ABC", "revenue", "change", "2025-06-30")
QUESTION = {
    "id": "example",
    "category": "growth",
    "question": "Compare sales for ABC and DEF.",
    "as_of": "2025-10-01T00:00:00Z",
}


def target() -> Row:
    return {
        "id": "example",
        "status": "answered",
        "issuers": ["ABC", "DEF"],
        "metrics": ["revenue"],
        "windows": {"ABC": ["2025-06-30", 8], "DEF": ["2025-06-30", 8]},
        "must_disclose": ["extra_week"],
        "goal": "describe",
        "kind": "descriptive",
        "values": [dict(issuer=KEY[0], metric=KEY[1], basis=KEY[2], end=KEY[3], value="0.12345", unit="fraction")],
    }


def example() -> Observation:
    return Observation(
        "S5",
        "answered",
        ["ABC", "DEF"],
        ["revenue"],
        target()["windows"],
        goal="describe",
        kind="descriptive",
        definition=True,
        disclosures={"extra_week"},
        values={KEY: Value(Decimal("0.12346"), "fraction")},
        counts=Counter(lineage=1, citations=2, resolved=2),
    )


@pytest.mark.parametrize(
    ("value", "unit", "reason"),
    [
        ("0.12346", "times", "unit"),
        ("-0.12345", "fraction", "sign"),
        ("0.12344", "fraction", "value"),
    ],
)
def test_decimal_rounding_and_wrong_values(value: str, unit: str, reason: str) -> None:
    obs = example()
    assert score(obs, target())["supported"]
    obs.values[KEY] = Value(Decimal(value), unit)
    result = score(obs, target())
    assert not result["supported"]
    assert result["cells"][0]["reason"] == reason
    assert result["counts"]["published"] == 1
    assert result["counts"].get("correct", 0) == 0


@pytest.mark.parametrize(("index", "other"), [(0, "DEF"), (1, "operating_cash_flow"), (2, "yoy"), (3, "2024-06-30")])
def test_matching_requires_all_coordinates(index: int, other: str) -> None:
    obs = example()
    key = list(KEY)
    key[index] = other
    obs.values[key[0], key[1], key[2], key[3]] = obs.values.pop(KEY)
    result = score(obs, target())
    assert result["failures"] == ["cells"]
    assert result["counts"].get("covered", 0) == 0


def test_no_credit_for_incomplete_claims_or_substitutions() -> None:
    obs = example()
    obs.disclosures.clear()
    assert score(obs, target())["missing"] == ["extra_week"]
    obs.counts["future_evidence"] = 1
    obs.counts["resolved"] = 1
    obs.counts["unsupported_claims"] = 1
    obs.definition = False
    obs.conditions.append({"metric_id": "revenue", "direction": "up"})
    result = score(obs, target() | {"forbidden_metrics": ["revenue"]})
    assert set(result["failures"]) == {
        "conditions",
        "definition",
        "disclosure",
        "evidence",
        "verification",
        "substitution",
    }


def test_gap_must_be_present_and_have_the_right_code() -> None:
    obs = example()
    obs.counts.clear()
    label = target()
    label["values"][0].update(gap="NOT_REPORTED", value=None)
    assert not score(obs, label)["supported"]
    obs.values[KEY] = Value(None, "fraction", "NOT_IN_SOURCE")
    assert not score(obs, label)["supported"]
    obs.values[KEY] = Value(None, "fraction", "NOT_REPORTED")
    assert score(obs, label)["supported"]


def test_shared_only_scores_selected_yoy_against_its_own_revenue_definition() -> None:
    label = study._rows(study.DATA / "shared/labels.jsonl")["s1-009"]
    obs = Observation(
        "S1",
        "answered",
        label["issuers"],
        label["metrics"],
        label["windows"],
        prior_end=label["prior_end"],
        definition=True,
        counts=Counter(lineage=1),
    )
    cell = label["s1_values"][0]
    key = cell["issuer"], cell["metric"], cell["basis"], cell["end"]
    obs.values[key] = Value(Decimal(cell["value"]), cell["unit"])
    assert score(obs, label)["supported"]
    obs.system = "S2"
    obs.issuers = [*obs.issuers, "NVDA"]
    assert not score(obs, label)["supported"]
    obs.values[key] = Value(Decimal(label["values"][0]["value"]), cell["unit"])
    assert score(obs, label)["supported"]


def test_intervals_pairing_and_repeated_variants() -> None:
    assert study.wilson(0, 0) is None
    assert study.wilson(1, 1) == [0.206549, 1.0]
    assert study.wilson(5, 10) == [0.236593, 0.763407]
    # Five discordant pairs in one direction: both extremes out of 2**5.
    assert study.mcnemar([True] * 5, [False] * 5)["p_value"] == 2 / 32
    assert study.mcnemar([False, True], [False, True])["p_value"] == 1
    rows = []
    for system in ("S4", "S5"):
        for i in range(3):
            obs = example()
            obs.system = system
            if i == 1 and system == "S4":
                obs.disclosures.clear()
            rows.append(score(obs, target()) | {"cluster": str(i // 2), "id": str(i)})
    summary = study.summarize(rows)
    assert summary["systems"]["S4"]["clusters"]["count"] == 1
    assert summary["paired"]["S4_S5"] == dict(pairs=2, only_first=0, only_second=1, p_value=1.0)
    assert summary["systems"]["S3"] == {"status": "not run"}


@pytest.fixture
def service(tmp_path: Path) -> Iterator[study.ComparisonService]:
    svc = study.ComparisonService(tmp_path)
    try:
        yield svc
    finally:
        svc.store.close()


def test_s1_fixture_and_investigation(service: study.ComparisonService) -> None:
    store = EvidenceStore()
    try:
        study._load_s1(store, service.store, "dev")
        cases = study._rows(study.DATA / "shared/questions.jsonl")
        assert len(cases) == 12
        obs = asyncio.run(study._investigate(cases["s1-009"], store))
        assert obs.counts["resolved"] == 4
        assert score(obs, study._rows(study.DATA / "shared/labels.jsonl")["s1-009"])["supported"]
    finally:
        store.close()


class Script:
    model = "scripted"

    def __init__(self, steps: list[str]):
        self.steps = iter(steps)
        self.prompts: list[tuple[str, Row]] = []

    async def complete(self, system: str, user: str) -> str:
        self.prompts.append((system, json.loads(user)))
        return next(self.steps)


def test_single_loop_and_offline_ablations_share_numbers(service: study.ComparisonService) -> None:
    case = study._rows(study.DATA / "dev/questions.jsonl")["d2-001"]
    provider = Script(['{"action":"emphasize","target":"endpoint_definition"}', '{"action":"finish"}'])
    service.provider = provider
    results = [
        asyncio.run(study._comparison(s, case, service, service.store.watermark())) for s in ("S2", "S3", "S4", "S5")
    ]
    plain, single, without, full = results
    assert plain.values
    assert all(r.values == plain.values for r in results)
    assert not plain.challenges
    assert not plain.checks
    assert all(r.checks["lineage"] == "pass" for r in (single, without, full))
    assert single.usage.provider_attempts == len(provider.prompts) == 2
    assert single.usage.tool_calls == len(single.issuers) + 1
    assert provider.prompts[1][1]["emphasized"] == ["endpoint_definition"]
    assert all(s.startswith("Act as supervisor.") and case["question"] not in str(data) for s, data in provider.prompts)
    assert all(r.usage.provider_attempts == 0 for r in (plain, without, full))


def test_single_agent_retries_then_rejects_unlisted_target(service: study.ComparisonService) -> None:
    case = study._rows(study.DATA / "dev/questions.jsonl")["d2-001"]
    service.provider = Script(['{"value":4000}', '{"action":"research","target":"not-on-menu"}'])
    obs = asyncio.run(study._comparison("S3", case, service, service.store.watermark()))
    assert obs.usage.provider_attempts == 2
    assert obs.counts["retries"] == obs.counts["fallbacks"] == 1
    assert obs.checks["lineage"] == "pass"


def test_caught_error_fails_and_does_not_expose_exception(
    service: study.ComparisonService, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(*args: object) -> None:
        del args
        raise RuntimeError("do not echo")

    monkeypatch.setattr(service, "prepare", crash)
    store = EvidenceStore()
    try:
        obs = asyncio.run(study.run_system("S2", QUESTION, service, service.store.watermark(), store))
    finally:
        store.close()
    result = score(obs, target())
    assert result["errors"] == ["RuntimeError"]
    assert not result["supported"]
    assert "do not echo" not in str(result)
    assert result["counts"]["labelled"] == 1


def test_blind_rotation_and_exact_frozen_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = tmp_path / "fixtures"
    for group in ("dev", "shared"):
        (data / group).mkdir(parents=True)
        for file in ("questions", "labels"):
            row = QUESTION if file == "questions" else target()
            (data / group / f"{file}.jsonl").write_text("\n".join(json.dumps(row | {"id": str(i)}) for i in range(2)))
    shutil.copyfile(study.DATA / "dev/s1.jsonl.gz", data / "dev/s1.jsonl.gz")
    monkeypatch.setattr(study, "DATA", data)
    order: list[str] = []
    original = study._rows

    def read(path: Path) -> dict[str, Row]:
        if path.name == "labels.jsonl":
            assert len(order) == 16
        return original(path)

    async def run(system: str, *args: object) -> Observation:
        del args
        order.append(system)
        obs = example()
        obs.system = system
        return obs

    monkeypatch.setattr(study, "_rows", read)
    monkeypatch.setattr(study, "run_system", run)
    published = data / "results"
    ws = tmp_path / "db"
    assert study.evaluate("dev", [], ws, published)
    assert order == ["S1", "S2", "S4", "S5", "S2", "S4", "S5", "S1"] * 2
    order.clear()
    assert study.evaluate("dev", [], ws, tmp_path / "out", check=True)
    order.clear()
    (published / "cases.jsonl").write_text("changed")
    assert not study.evaluate("dev", [], ws, published, check=True)
    assert (published / "cases.jsonl").read_text() == "changed"
    with pytest.raises(ValueError, match="Check requires"):
        study.evaluate("dev", ["S2"], ws, published, check=True)
    with pytest.raises(ValueError, match="cannot run offline"):
        study.evaluate("dev", ["S3"], ws, published)


def test_revision_effects_are_paired_by_id_and_require_a_revision() -> None:
    rows = []
    for system in ("S4", "S5"):
        for key in ("repair", "harm", "unrelated"):
            obs = example()
            obs.system = system
            if system == "S5" and key != "unrelated":
                obs.counts["revisions"] = 1
            if (system == "S4" and key == "repair") or (system == "S5" and key != "repair"):
                obs.values.clear()
                obs.counts["lineage"] = 0
            rows.append(score(obs, target()) | {"cluster": key, "id": key})
    assert study.summarize(rows)["correction"] == {
        "revised": 2,
        "repairs": ["repair"],
        "harmful": ["harm"],
        "withdrawals": ["harm"],
    }


def test_comparison_projects_the_latest_yoy_and_prior_date(service: study.ComparisonService) -> None:
    case = QUESTION | {
        "question": "Compare operating margin for MSFT and GOOGL in the latest quarter.",
        "issuer": "MSFT",
        "as_of": "2026-12-27T00:00:00Z",
    }
    obs = asyncio.run(study._comparison("S2", case, service, service.store.watermark()))
    assert obs.prior_end
    end = obs.windows["MSFT"][0]
    assert obs.values["MSFT", "operating_margin", "yoy", end].value is not None
