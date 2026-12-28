"""D4 protocol and replay checks. No other evaluation runner is invoked."""

import json
import math
from datetime import UTC, datetime

import pytest

from qfin_agent.evals import retrieval_v04 as d4
from qfin_agent.evals.dataset import Dataset, Question


def test_replay_ranks_before_labels_and_reproduces_all_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    rank = d4.Search.rank
    read = Dataset.labels
    seen: set[tuple[str, str]] = set()

    def track(search: d4.Search, q: Question, system: str) -> list[str]:
        seen.add((q.id, system))
        return rank(search, q, system)

    def after_ranking(data: Dataset) -> dict:
        assert seen == {(q.id, s) for sample in d4.questions(data).values() for q in sample for s in d4.SYSTEMS}
        return read(data)

    monkeypatch.setattr(d4.Search, "rank", track)
    monkeypatch.setattr(Dataset, "labels", after_ranking)
    summary, cases = d4.evaluate()
    assert summary == json.loads((d4.D4 / "results.json").read_text())
    assert cases == [json.loads(line) for line in (d4.D4 / "cases.jsonl").read_text().splitlines()]
    for split in ("published", "line_items"):
        rows = [row for row in cases if row["split"] == split]
        assert len(rows) == summary[split]["all"]["clusters"]
        assert len({row["id"] for row in rows}) == len(rows)
        assert {row["style"] for row in rows} == set(d4.STYLES)
        assert summary["R4"][split]["missing_queries"] > 0
        for row in rows:
            assert len(row["evidence"]) == (2 if row["style"] == "two_part" else 1)
            for system in d4.SYSTEMS:
                ids = row[system]["top20"]
                assert len(ids) == len(set(ids)) <= 20
                assert row[system]["all_at_5"] == all(set(point).intersection(ids[:5]) for point in row["evidence"])


def test_scope_and_expansion_precede_ranking() -> None:
    data = Dataset(d4.EVALS, verify=False)
    search = d4.Search(data)
    question = Question(
        id="example",
        split="dev",
        slice="text",
        style="two_part",
        as_of=datetime(2021, 6, 30, tzinfo=UTC),
        question="Why did Apple's R&D rise in fiscal 2019, and why did Amazon's cost of sales rise in fiscal 2020?",
    )
    parts = search.queries(question, "R3")
    assert [part.documents for part in parts] == [("AAPL-FY2019",), ("AMZN-FY2020",)]
    assert "research and development" in parts[0].text
    assert "merchandise costs" not in parts[0].text
    assert "merchandise costs" in parts[1].text
    early = question.model_copy(update={"as_of": datetime(2018, 1, 1, tzinfo=UTC)})
    for s in d4.SYSTEMS:
        assert all(not query.documents for query in search.queries(early, s))
    single = question.model_copy(update={"question": "Why did Apple's R&D rise in fiscal 2019?"})
    assert len(search.queries(single, "R0")[0].documents) == 2
    assert search.queries(single, "R1") == [d4.Query(single.question, ("AAPL-FY2019",))]
    assert search.queries(single, "R2") == search.queries(single, "R3")


def test_score_counts_alternatives_once_and_requires_every_point() -> None:
    groups = [{"a", "b"}, {"c"}]
    result = d4.score(["x", "a", "b", "y", "z", "c"], groups)
    assert result["point_ranks"] == [2, 6]
    assert not result["all_at_5"]
    assert result["points_at_5"] == 1
    assert result["points_at_20"] == 2
    assert result["relevant_at_5"] == 2
    assert result["reciprocal_rank"] == 0.5
    assert result["ndcg_at_10"] == pytest.approx(
        sum(1 / math.log2(i) for i in (3, 4, 7)) / sum(1 / math.log2(i) for i in (2, 3, 4))
    )
    assert d4.score([], groups)["reciprocal_rank"] == 0
    assert d4.score(["a", "c"], groups)["all_at_5"]
    assert d4.score([str(i) for i in range(20)] + ["a"], groups)["reciprocal_rank"] == 1 / 21


def test_report_counts_losses_and_short_results() -> None:
    hit, miss = d4.score(["a"], [{"a"}]), d4.score([], [{"a"}])
    result = d4.summarize(
        [
            {"id": "lost", "evidence": [["a"]], "R0": hit, "R1": miss, "R2": miss, "R3": miss},
            {"id": "won", "evidence": [["a"]], "R0": miss, "R1": hit, "R2": hit, "R3": hit},
        ]
    )
    assert result["paired_all_required_at_5"]["R1_vs_R0"] == {
        "wins": ["won"],
        "losses": ["lost"],
        "delta": 0,
        "p_exact": 1.0,
    }
    assert result["systems"]["R1"]["precision_at_5"]["rate"] == 0.1
    assert result["systems"]["R1"]["reconciled_quote_rate"] is None
    assert d4.proportion(1, 2)["wilson95"] == pytest.approx([0.0945312, 0.9054688], abs=1e-6)
