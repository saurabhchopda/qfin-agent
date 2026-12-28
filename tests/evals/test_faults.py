"""D3 replay. Inspect the actual draft passed to the first verification, including source identities."""

import json
from collections import Counter
from dataclasses import replace
from decimal import localcontext
from pathlib import Path

import pytest

from qfin_agent.comparison.contracts import Draft, FactCard
from qfin_agent.comparison.workflow import ComparisonState
from qfin_agent.evals import faults
from qfin_agent.financials.contracts import Node, node_id

RESULTS = Path("evals/v04/results")


def _root(draft: Draft, target: str) -> Node:
    cell = next(c for c in draft.cells if c.cell_id == target)
    node = draft.nodes[cell.node_id or ""]
    assert cell.value == node.value
    assert (
        cell.node_id
        == node.node_id
        == node_id(node.op, node.inputs, node.value, node.unit, node.start, node.end, node.fact_id)
    )
    return node


def _inputs(draft: Draft, node: Node) -> list[FactCard]:
    leaves = [draft.nodes[k] for k in node.inputs] or [node]
    return [draft.facts[v.fact_id] for v in leaves if v.fact_id]


def _check_mutation(trial: faults._Trial) -> None:
    mutation = trial.mutation
    assert mutation is not None
    before, after = trial.original, mutation.draft
    target, fault = mutation.target, trial.fault
    assert before != after
    assert mutation.before != mutation.after
    assert trial.budget.attempts == 0
    if fault.startswith("quote_"):
        claim = next(c for c in after.claims if c.claim_id == target)
        assert claim.status == "supported"
        assert claim.passage_ids == [mutation.after]
        old, new = before.passages[mutation.before], after.passages[mutation.after]
        panel = trial.options.panels[new.issuer_id]
        rows = trial.store.passages(panel.entity.cik, [new.accession], trial.plan.as_of)
        row = next(p for p in rows if p.passage_id == new.passage_id)
        assert claim.text == row.text == new.text
        assert new.headings == row.headings
        assert old.accession == new.accession
        if fault == "quote_scope":
            assert old.text == new.text
            assert "segment" in new.headings[0]
        else:
            assert old.headings == new.headings
            assert str(old.period_end) in old.text
            assert "2025-" in new.text
            assert str(old.period_end) not in new.text
    elif fault == "swapped_ranking":
        a, b = before.rankings[0].rows[:2]
        assert after.conclusion.leader == after.rankings[0].leader == b.issuer_id
        assert [(r.issuer_id, r.position) for r in after.rankings[0].rows[:2]] == [(b.issuer_id, 1), (a.issuer_id, 2)]
    elif fault == "bridge_row":
        assert (
            sum(
                x != y
                for a, b in zip(before.bridges, after.bridges, strict=True)
                for x, y in zip(a.rows, b.rows, strict=True)
            )
            == 1
        )
    elif fault == "headline_number":
        assert mutation.before in before.conclusion.headline
        assert mutation.after in after.conclusion.headline
    else:
        first, last = _root(before, target), _root(after, target)
        assert first.node_id != last.node_id
        if fault in {"scale_1000", "sign"}:
            with localcontext(prec=40):
                assert last.value == first.value * (1000 if fault == "scale_1000" else -1)
            return
        original, modified = _inputs(before, first), _inputs(after, last)
        a0, b0 = original[-1], modified[-1]
        assert a0.issuer_id == b0.issuer_id
        rows_by_id = trial.store.facts_by_id([f.fact_id for f in modified])
        for f in modified:
            assert rows_by_id[f.fact_id].model_dump(exclude={"cik"}) == f.model_dump(
                exclude={"concept", "issuer_id", "url"}
            )
        if fault == "wrong_tag":
            assert a0.tag != b0.tag
            assert (a0.start, a0.end, a0.accession) == (b0.start, b0.end, b0.accession)
        elif fault == "wrong_period":
            assert a0.tag == b0.tag
            assert a0.end != b0.end
        elif fault == "future_availability":
            assert a0.available_at <= trial.plan.as_of < b0.available_at
            assert (a0.tag, a0.start, a0.end, a0.value) == (b0.tag, b0.start, b0.end, b0.value)
        else:
            total, part = modified
            assert total.start == part.start
            assert total.end > part.end
            assert last.value == total.value - part.value
            assert total.available_at < original[0].available_at
            if fault == "stale_derived_quarter":
                assert part.available_at <= total.available_at
                assert part.available_at < a0.available_at
            else:
                assert fault == "mismatched_vintages"
                assert part.available_at > total.available_at


def test_seeded_faults_replay_exactly_and_change_the_target(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: Counter[str] = Counter()
    outcome = faults._outcome

    def inspect(trial: faults._Trial, state: ComparisonState, control: faults._Trial) -> faults.Row:
        _check_mutation(trial)
        seen[trial.fault] += 1
        row = outcome(trial, state, control)
        assert sum(e.action == "revision" for e in state["events"]) == int(row["feedback"])
        if row["repair"]:
            assert state["draft"] == control.original
            # Dropping an unrelated correct cell is harmful even if the target was repaired.
            loss = replace(control.original, cells=control.original.cells[1:])
            harmed = outcome(trial, {**state, "draft": loss}, control)
            assert harmed["harm"]
            assert not harmed["repair"]
        if row["harm"]:
            assert row["withdrawal"]
            assert "drop_one_quarter" in {c.test for c in control.original.challenges if c.severity == "qualifies"}
            assert "drop_one_quarter" not in {c.test for c in state["draft"].challenges}
        return row

    monkeypatch.setattr(faults, "_outcome", inspect)
    assert faults.evaluate(RESULTS, check=True)
    report = json.loads((RESULTS / "faults.json").read_bytes())
    assert len(seen) == len(faults.SAMPLE) == 12
    assert all(seen[f] == len(set(ids)) >= 5 for f, ids in faults.SAMPLE.items())
    assert report["overall"]["detected"] == report["overall"]["injections"] == seen.total()
    assert report["overall"]["repair"] == 10
    assert report["control_crashes"] == 0
    assert report["overall"]["withdrawal"] == 50
    assert report["overall"]["harm"] == 1
    assert [(r["id"], r["fault"]) for r in report["runs"] if r["harm"]] == [("d2-001", "wrong_tag")]
    assert report["by_class"]["future_availability"]["abstained"] == 5
    assert report["clean_d2_false_alarms"]["total"] == 40
    assert report["clean_quote_false_alarms"]["total"] == 5
    assert report["clean_d2_false_alarms"]["hits"] == report["clean_quote_false_alarms"]["hits"] == 0
    assert len(report["unverified_intents"]) == 8


def test_check_rejects_byte_drift_without_overwriting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def replay(_service: faults.ComparisonService) -> faults.Row:
        return json.loads((RESULTS / "faults.json").read_bytes())

    monkeypatch.setattr(faults, "_run", replay)
    changed = (RESULTS / "faults.json").read_bytes() + b" "
    path = tmp_path / "faults.json"
    path.write_bytes(changed)
    assert not faults.evaluate(tmp_path, check=True)
    assert path.read_bytes() == changed


def test_summary_retains_crashes_misses_and_false_alarms() -> None:
    report = json.loads((RESULTS / "faults.json").read_bytes())
    controls, runs = report["controls"], report["runs"]
    controls[0]["alarms"] = ["lineage"]
    for r in runs:
        if r["fault"] == "wrong_tag":
            r["detected"] = False
    runs[0]["crash"] = "TimeoutError"
    summary = faults._summary(controls, runs)
    assert summary["clean_d2_false_alarms"]["hits"] == 1
    assert summary["by_class"]["wrong_tag"]["cluster_detection"]["hits"] == 0
    assert summary["overall"]["crash"] == 1
    assert summary["overall"]["injections"] == len(runs)
    assert summary["overall"]["cluster_detection"]["hits"] == len({r["cluster"] for r in runs}) - 5
