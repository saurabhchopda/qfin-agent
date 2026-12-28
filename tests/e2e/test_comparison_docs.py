"""Tie the comparison claims to the frozen artifacts rather than a second results table."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "evals/v04/results"


def ratio(result):
    return f"{result['count']}/{result['total']}"


def test_offline_numbers_in_readme():
    readme = " ".join((ROOT / "README.md").read_text().split())
    data = json.loads((RESULTS / "summary.json").read_bytes())["splits"]
    held = json.loads((RESULTS / "heldout/summary.json").read_bytes())["splits"]["heldout"]
    for key in ("S1", "S2", "S4", "S5"):
        counts = [ratio(split["systems"][key]["supported"]) for split in (data["dev"], data["shared"], held)]
        assert f"| {key} | " + " | ".join(counts) + " |" in readme
    default = data["dev"]["systems"]["S4"]
    for field, phrase in (
        ("coverage", "keyed cells returned"),
        ("correct_published", "returned cells correct"),
        ("correct_bridges", "keyed bridge values correct"),
        ("required_disclosure", "required disclosures"),
        ("false_qualification", "false qualifications"),
    ):
        assert f"{ratio(default[field])} {phrase}" in readme
    faults = json.loads((RESULTS / "faults.json").read_bytes())["overall"]
    assert f"{faults['detected']}/{faults['injections']} injected faults" in readme
    assert (
        f"{faults['repair']} repairs, {faults['withdrawal']} withdrawals and {faults['harm']} harmful revision"
        in readme
    )
    latency = json.loads((RESULTS / "latency.json").read_bytes())
    flagship = next(row for row in latency["results"] if row["scenario"] == 1 and row["concurrency"] == 1)
    assert f"{flagship['ms']['p95']:.0f} ms over {flagship['requests']} warm runs" in readme
    example = (ROOT / "docs/comparison-example.md").read_text()
    for row in example.split("## Ranking")[1].split("## Calendars")[0].splitlines():
        if "Meets conditions" in row:
            _, symbol, _, value, *_ = (item.strip() for item in row.split("|"))
            assert f"{symbol} {value}" in readme


def test_original_results_stay_distinct_from_development_and_review():
    def default(group):
        report = json.loads((RESULTS / group / "summary.json").read_bytes())
        return report["splits"]["heldout"]["systems"]["S4"]

    readme = " ".join((ROOT / "README.md").read_text().split())
    initial = default("heldout")
    adapted = default("adapted")
    assert default("headlines") == adapted
    assert f"{ratio(initial['coverage'])} keyed cells" in readme
    bridge = initial["correct_bridges"]
    assert f"Of {bridge['total']} returned keyed bridge figures, {bridge['count']} matched" in readme
    assert f"{ratio(adapted['correct_bridges'])} bridge figures" in readme
    assert f"{ratio(adapted['supported'])} supported cases" in readme
    review = RESULTS / "review"
    first, repeat, judgments = [
        [json.loads(row) for row in (review / name).read_text().splitlines()]
        for name in ("first.jsonl", "repeat.jsonl", "judgments.jsonl")
    ]
    assert len(first) == 48
    assert len(repeat) == 12
    assert [r["value"] for r in first[3::4]] == [r["value"] for r in repeat]
    assert all(r["matches"] for r in first + repeat)
    for rows, description in ((first, "printed values"), (repeat, "repeats")):
        assert f"{len(rows)}/{len(rows)} {description}" in readme
    commentary = json.loads((RESULTS / "heldout/commentary_summary.json").read_bytes())
    claims = [r for r in judgments if r["type"] == "commentary"]
    assert len(claims) == commentary["review_candidates"] == 3
    assert sum(r["answers_question"] for r in claims) == 2
    assert f"claims from {commentary['questions']} questions" in readme
