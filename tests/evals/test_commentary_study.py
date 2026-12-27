"""Synthetic MD&A and company facts only. Never open a real evaluation split."""

import json
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from qfin_agent.evals import commentary_study as study
from qfin_agent.evals.comparison import Row
from qfin_agent.financials.contracts import Entity, FilingRef, PassageRow, RawFact, fact_id
from qfin_agent.financials.panel import FinancialPanel
from qfin_agent.financials.store import FinancialStore, IngestBatch

AT = datetime(2022, 11, 1, tzinfo=UTC)
GOOD = "R&D increased 17% due to hiring."
BAD = "R&D decreased 17% due to turnover."
QUESTION = dict(issuer="S", line="research_development", as_of=AT.isoformat(), question="Why did R&D change?")


def fact(year: int, dollars: int) -> RawFact:
    tag = "ResearchAndDevelopmentExpense"
    start, end, value = date(year, 7, 1), date(year, 9, 30), Decimal(dollars)
    return RawFact(
        fact_id=fact_id("a", tag, "USD", start, end, value),
        cik=1,
        accession="a",
        tag=tag,
        unit="USD",
        start=start,
        end=end,
        value=value,
    )


def passage(accession: str, key: str, text: str) -> PassageRow:
    return PassageRow(passage_id=key, accession=accession, ordinal=1, text=text, headings=[], text_sha256="fixture")


@pytest.fixture
def sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(study, "DATA", tmp_path)
    (tmp_path / "manifest.json").write_text("{}")
    entity = Entity(
        cik=1,
        issuer_id="S",
        name="Sample",
        tickers=[],
        aliases=[],
        template="general",
        fiscal_year_end="1231",
        sic=None,
    )
    refs = []
    for accession in ("a", "b", "future"):
        when = AT + timedelta(days=int(accession == "future"))
        refs.append(
            FilingRef(
                accession=accession,
                cik=1,
                form="10-Q",
                period_end=date(2022, 9, 30),
                accepted_at=when,
                available_at=when,
                filed_on=when.date(),
            )
        )
    with closing(FinancialStore(tmp_path / "evidence.sqlite")) as store:
        store.ingest(
            IngestBatch(
                entities=[entity],
                filings=refs,
                facts=[fact(2021, 100_000_000), fact(2022, 117_000_000)],
                passages=[
                    passage("a", "p1", BAD),
                    passage("a", "p2", GOOD),
                    passage("b", "p3", BAD),
                    passage("future", "p4", GOOD),
                ],
            )
        )
    prompts, labels = [], []
    for i in range(60):
        accession, pid, quote = ("a", "p2", GOOD) if i % 2 == 0 else ("b", "p3", BAD)
        prompts.append(dict(QUESTION, id=str(i), accession=accession, cluster=str(i % 2)))
        labels.append(
            dict(
                id=str(i),
                points=[dict(accession=accession, passages=[pid], quote=quote)],
                provenance={"origin": "model_from_filing", "checked_by": None},
            )
        )
    for name, records in (("questions", prompts), ("labels", labels[::-1])):
        (tmp_path / f"commentary_{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return tmp_path


def test_separate_results_after_all_searches(sample: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = sample / "results"
    key = sample / "commentary_labels.jsonl"
    hidden = key.rename(sample / "hidden")
    original = study._commentary
    calls = 0

    def observe(q: study.Question, panel: FinancialPanel, ref: FilingRef, target: list[PassageRow]) -> Row:
        nonlocal calls
        calls += 1
        result = original(q, panel, ref, target)
        if calls == 60:
            hidden.rename(key)
        return result

    monkeypatch.setattr(study, "_commentary", observe)
    assert study.evaluate(sample, output)
    summary = json.loads((output / "commentary_summary.json").read_text())
    assert summary["questions"] == 60
    assert summary["clusters"] == 2
    assert summary["withdrawn_without_retry"]["hits"] == 60
    assert summary["commentary"]["withdrawn"]["hits"] == 30
    assert summary["reconciled_on_key"] == study.proportion(30, 60)
    assert summary["paired_all_required_at_5"]["R1_vs_R0"]["pairs"] == 2
    assert summary["systems"]["R3"]["all_required_at_5"]["hits"] == 60
    assert json.loads((output / "commentary_timings.json").read_text())["R0"]["search"]["n"] == 60
    cases = [json.loads(s) for s in (output / "commentary_cases.jsonl").read_text().splitlines()]
    assert set(cases[0]["R0"]["top20"]) == {"p1", "p2", "p3"}
    assert set(cases[0]["R1"]["top20"]) == {"p1", "p2"}
    assert [a["status"] for a in cases[0]["commentary"]["attempts"]] == ["conflicts", "reconciled"]
    assert cases[1]["commentary"]["status"] == "withdrawn"
    review = [json.loads(s) for s in (output / "commentary_review.jsonl").read_text().splitlines()]
    assert [r["id"] for r in review] == [str(i) for i in range(0, 60, 2)]
    assert all(r["claim"] == GOOD and "evidence" not in r and "status" not in r for r in review)


def test_crashes_remain_failures(sample: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def crash(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError

    monkeypatch.setattr(study, "search", crash)
    monkeypatch.setattr(study, "_rank", crash)
    assert study.evaluate(sample, sample)
    summary = json.loads((sample / "commentary_summary.json").read_text())
    assert summary["review_shortfall"] == 30
    assert summary["commentary"]["error"]["hits"] == 60
    assert summary["systems"]["R1"]["all_required_at_5"] == study.proportion(0, 60)


@pytest.mark.parametrize("problem", ["missing_manifest", "small", "duplicate", "future", "wrong_quote", "wrong_id"])
def test_refuses_invalid_inputs(sample: Path, problem: str) -> None:
    path = sample / ("commentary_labels.jsonl" if problem.startswith("wrong") else "commentary_questions.jsonl")
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    if problem == "missing_manifest":
        (sample / "manifest.json").unlink()
    elif problem == "small":
        rows.pop()
    elif problem == "duplicate":
        rows.append(rows[0])
    elif problem == "future":
        rows[0]["accession"] = "future"
    elif problem == "wrong_id":
        rows[0]["id"] = "unknown"
    else:
        rows[0]["points"][0]["quote"] = "invented"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match=r"manifest|60 valid|duplicate|Ineligible|Invalid evidence|IDs differ"):
        study.evaluate(sample, sample)
    assert not (sample / "commentary_summary.json").exists()
