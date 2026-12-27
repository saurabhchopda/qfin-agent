"""Paired offline comparisons. Finish every system before opening either answer key."""

from __future__ import annotations

import asyncio
import gzip
import json
import math
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal, localcontext
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Any

from qfin_agent.comparison.budget import RunBudget
from qfin_agent.comparison.contracts import (
    ComparisonIntent,
    ComparisonRecord,
    ComparisonRequest,
    CostBridge,
    Draft,
    IssuerWindow,
)
from qfin_agent.comparison.service import ComparisonService
from qfin_agent.comparison.workflow import ComparisonState, ComparisonWorkflow
from qfin_agent.evals.experiment import mcnemar
from qfin_agent.evals.single_agent import single_agent
from qfin_agent.evidence.models import DocumentVersion, Issuer
from qfin_agent.evidence.store import EvidenceStore
from qfin_agent.financials.contracts import Node
from qfin_agent.financials.registry import ROOT
from qfin_agent.financials.store import FinancialStore
from qfin_agent.investigation.contracts import Usage
from qfin_agent.runs import InvestigationRequest, canonical, digest
from qfin_agent.sec import Fetched, first_usable, parse_filing
from qfin_agent.service import AnalystService

DATA = Path("evals/v04")
FROZEN_VERSION = "0.4.0"
SYSTEMS = ("S1", "S2", "S3", "S4", "S5")
OFFLINE = ("S1", "S2", "S4", "S5")
LIMITS = {"max_calls": 16, "max_tools": 48, "deadline_s": 60, "concurrency": 3}
type Row = dict[str, Any]
type Key = tuple[str, str, str, str]  # issuer, metric, basis, end


def _rows(path: Path) -> dict[str, Row]:
    records = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    indexed = {r["id"]: r for r in records}
    if not indexed or len(indexed) != len(records):
        raise ValueError(f"Missing or duplicate case IDs in {path.name}")
    return indexed


def build_s1(raw: Path, folder: Path = DATA / "dev") -> None:
    """Rebuild the small v0.3 fixture from the identified SEC responses, without reading labels.

    Keep the latest eligible periodic filing per question cutoff in the recent index.
    parse_filing reads both current and prior columns from each of these accessions.
    """
    sources = {r["file"]: r for r in json.loads((folder / "sources.json").read_text("utf-8"))}
    cutoffs = {datetime.fromisoformat(q["as_of"]) for q in _rows(folder / "questions.jsonl").values()}

    def read(name: str) -> Fetched:
        data = gzip.decompress((raw / name).read_bytes())
        source = sources[name]
        if sha256(data).hexdigest() != source["sha256_uncompressed"]:
            raise ValueError(f"Source mismatch: {name}")
        return Fetched(
            url=source["url"],
            sha256=source["sha256_uncompressed"],
            body=data.decode(),
            retrieved_at=datetime.fromisoformat(source["retrieved_at"]),
            from_cache=True,
        )

    docs = []
    for name in sorted(sources):
        if not name.startswith("cf_"):
            continue
        issuer = name[3:].split(".")[0]
        facts = read(name)
        submissions = read(f"sub_{issuer}.json.gz")
        index = json.loads(submissions.body)["filings"]["recent"]
        candidates = [
            (first_usable(datetime.fromisoformat(index["acceptanceDateTime"][i])), index["accessionNumber"][i])
            for i, form in enumerate(index["form"])
            if form in {"10-Q", "10-K"}
        ]
        latest = {max((r for r in candidates if r[0] <= cut), default=None) for cut in cutoffs}
        for _, accession in sorted(r for r in latest if r):
            docs.append(parse_filing(issuer, accession, facts, submissions).model_dump_json())
    (folder / "s1.jsonl.gz").write_bytes(gzip.compress(("\n".join(docs) + "\n").encode(), mtime=0))


def _load_s1(store: EvidenceStore, financial: FinancialStore, split: str) -> None:
    # Use the same directory of names and aliases, with the original investigation parser.
    aliases = json.loads((ROOT / "aliases.json").read_text("utf-8"))
    for e in financial.entities():
        store.add_issuer(
            Issuer(
                issuer_id=e.issuer_id,
                name=e.name,
                ticker=e.issuer_id,
                cik=str(e.cik),
                aliases=sorted({*e.tickers, *e.aliases, *aliases.get(e.issuer_id, [])}),
            )
        )
    for group in dict.fromkeys(["dev", split]):
        fixture = DATA / group / "s1.jsonl.gz"
        if group != "dev" and not fixture.exists():
            continue
        with gzip.open(fixture, "rb") as stream:
            for line in stream:
                store.add_document(DocumentVersion.model_validate_json(line))


@dataclass(frozen=True)
class Value:
    value: Decimal | None
    unit: str
    gap: str | None = None


@dataclass
class Observation:
    system: str
    status: str
    issuers: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    windows: dict[str, list[Any]] = field(default_factory=dict)
    conditions: list[Row] = field(default_factory=list)
    values: dict[Key, Value] = field(default_factory=dict)
    goal: str | None = None
    objective: str | None = None
    theme: str | None = None
    leader: str | None = None
    kind: str | None = None
    strength: str | None = None
    ranking: list[str] | None = None
    leaders: dict[str, str | None] = field(default_factory=dict)
    disclosures: set[str] = field(default_factory=set)
    qualifications: set[str] = field(default_factory=set)
    alternatives: list[str] = field(default_factory=list)
    challenges: int = 0
    bridges: list[CostBridge] = field(default_factory=list)
    definition: bool = False
    prior_end: str | None = None
    usage: Usage = field(default_factory=lambda: Usage(provider_attempts=0, tool_calls=0))
    counts: Counter[str] = field(default_factory=Counter)
    checks: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    message: str = ""


async def _investigate(case: Row, store: EvidenceStore) -> Observation:
    req = InvestigationRequest.model_validate(dict(question=case["question"], as_of=case["as_of"], **LIMITS))
    record, timing = await AnalystService(store).investigate(req)
    intent = record.interpretation
    obs = Observation(
        "S1",
        record.answer.status.value,
        [intent.issuer.issuer_id] if intent.issuer else [],
        [intent.metric] if intent.metric else [],
        definition=bool(intent.message or (record.comparison and record.comparison.formula)),
        message=record.answer.detail if not record.comparison else "",
    )
    if timing.usage:
        obs.usage = timing.usage
    audit = record.investigation
    if audit:
        obs.counts["retries"] = sum(e.action == "retry" for e in audit.events)
        obs.counts["claims"] = len(audit.accepted_ids)
        obs.counts["revisions"] = len(audit.revisions)
        obs.counts["withdrawals"] = sum(not r.replacement_id for r in audit.revisions)
    obs.counts["future_evidence"] = sum(d.available_at > req.as_of for d in record.evidence)
    if intent.issuer and (result := record.comparison):
        key = intent.issuer.issuer_id
        obs.windows[key] = [str(result.period_end), 4]
        obs.prior_end = str(result.prior_period_end)
        obs.values[key, result.metric, "yoy" if result.months == 3 else f"{result.months}m", str(result.period_end)] = (
            Value(result.change_bps, "bps")
        )
        facts = {f.fact_id: f for d in store.view(intent.issuer, req.as_of).documents if d.accession for f in d.facts}
        obs.counts["citations"] = len(result.operands)
        obs.counts["resolved"] = sum(o.fact_id in facts and facts[o.fact_id].value == o.value for o in result.operands)
        obs.counts["lineage"] = int(len(result.operands) == obs.counts["resolved"] == 4)
    return obs


def _arithmetic(node: Node, nodes: dict[str, Node]) -> bool:
    """Check arithmetic even where there is no independent worksheet coordinate."""
    with localcontext(prec=40):
        args = [nodes[k].value for k in node.inputs]
        match node.op:
            case "sum":
                result = sum(args, Decimal())
            case "average":
                result = sum(args, Decimal()) / len(args)
            case "scale" if node.start and len(args) == 1:
                result = args[0] / max(1, ((node.end - node.start).days + 4) // 7)
            case "subtract" if len(args) == 2:
                result = args[0] - args[1]
            case "change_bps" if len(args) == 2:
                result = (args[0] - args[1]) * 10000
            case "divide" | "growth" if len(args) == 2 and args[1] > 0:
                result = args[0] / args[1] - int(node.op == "growth")
            case _:
                return False
        return result == node.value


def _evidence(
    obs: Observation,
    result: ComparisonRecord | Draft,
    service: ComparisonService,
    req: ComparisonRequest,
    watermark: int,
) -> None:
    """Audit the emitted graph without running the product verifier on an ablation."""
    counts = obs.counts
    for node in result.nodes.values():
        if node.op != "fact":
            counts["calculations"] += 1
            if not node.inputs or set(node.inputs) - result.nodes.keys() or not _arithmetic(node, result.nodes):
                counts["formula_errors"] += 1
    facts = service.store.facts_by_id(list(result.facts))
    ciks = {e.issuer_id: e.cik for e in service.store.entities(req.as_of, watermark)}
    valid = {
        key
        for key, card in result.facts.items()
        if (row := facts.get(key))
        and row.cik == ciks.get(card.issuer_id)
        and row.accession == card.accession
        and row.tag == card.tag
        and row.value == card.value
        and row.end == card.end
        and row.start == card.start
        and row.unit == card.unit
        and row.available_at == card.available_at
        and card.accession.replace("-", "") in card.url
    }
    passages = {
        key
        for key, p in result.passages.items()
        if p.issuer_id in ciks
        and any(
            r.passage_id == key and r.text == p.text
            for r in service.store.passages(ciks[p.issuer_id], [p.accession], req.as_of, watermark)
        )
    }
    counts["future_evidence"] = sum(c.available_at > req.as_of for c in result.facts.values()) + sum(
        c.available_at > req.as_of for c in result.passages.values()
    )
    counts["citations"] = len(result.facts) + len(result.passages)
    counts["resolved"] = len(valid) + len(passages)
    leaves: dict[str, set[str]] = {}

    def trace(key: str) -> set[str]:
        if key not in leaves:
            n = result.nodes.get(key)
            leaves[key] = set()
            if n and n.op == "fact" and n.fact_id in valid:
                card = result.facts[n.fact_id]
                if n.value == card.value and n.unit == card.unit:
                    leaves[key] = {card.issuer_id}
            elif n and n.inputs:
                inputs = [trace(i) for i in n.inputs]
                if all(inputs):
                    leaves[key] = set().union(*inputs)
        return leaves[key]

    cells = set()
    for cell in result.cells:
        if cell.value is None:
            continue
        root = result.nodes.get(cell.node_id or "")
        if root and (root.value, root.unit) == (cell.value, cell.unit) and trace(root.node_id) == {cell.issuer_id}:
            cells.add(cell.cell_id)
    counts["lineage"] = len(cells)
    for bridge in result.bridges:
        roots = [
            (bridge.total_node_id, bridge.total_bps),
            (bridge.other_node_id, bridge.other_bps),
            *((row.node_id, row.contribution_bps) for row in bridge.rows),
        ]
        for key, value in roots:
            counts["bridge_values"] += 1
            if key and trace(key) and result.nodes[key].value == value and result.nodes[key].unit == "bps":
                counts["bridge_lineage"] += 1
    for claim in result.claims:
        if claim.status == "withdrawn":
            counts["withdrawals"] += 1
        elif claim.status == "supported":
            counts["claims"] += 1
            if (
                not (claim.cell_ids or claim.passage_ids)
                or set(claim.cell_ids) - cells
                or set(claim.passage_ids) - passages
                or any(
                    claim.text not in result.passages[p].text or result.passages[p].issuer_id not in claim.issuer_ids
                    for p in claim.passage_ids
                )
            ):
                counts["unsupported_claims"] += 1


def _observe(
    obs: Observation,
    intent: ComparisonIntent,
    windows: Sequence[IssuerWindow],
    result: ComparisonRecord | Draft,
    shared_issuer: str | None,
) -> None:
    obs.message = intent.message
    obs.issuers = intent.issuers
    obs.metrics = intent.metrics
    obs.goal = intent.goal
    obs.theme = intent.theme
    obs.objective = intent.objective
    obs.conditions = [c.model_dump() for c in intent.conditions]
    obs.alternatives = intent.options
    obs.definition = bool(intent.reading and all(t.definition for t in result.rankings))
    if intent.status == "ok":
        obs.kind = result.conclusion.kind
        obs.leader = result.conclusion.leader
        obs.strength = result.conclusion.strength
    obs.bridges = result.bridges
    obs.challenges = len(result.challenges)
    obs.qualifications = {c.test for c in result.challenges if c.severity == "qualifies"}
    obs.disclosures = {c.test for c in result.challenges}
    for w in windows:
        obs.windows[w.issuer_id] = [str(w.quarter_ends[-1]), len(w.quarter_ends)]
        if w.newer_quarter_excluded:
            obs.disclosures.add("newer_quarter_excluded")
        if len(set(w.weeks)) > 1:
            obs.disclosures.add("unequal_weeks")
    for rank in result.rankings:
        if rank.primary:
            obs.ranking = [r.issuer_id for r in sorted(rank.rows, key=lambda r: r.position or 999) if r.position]
        else:
            obs.leaders[rank.metric_id] = rank.leader
    for cell in result.cells:
        key = cell.issuer_id, cell.metric_id, cell.basis, str(cell.end)
        if key in obs.values:
            obs.errors.append("duplicate_cell")
        obs.values[key] = Value(cell.value, cell.unit, cell.gap.code if cell.gap else None)
        if (
            cell.issuer_id == shared_issuer
            and cell.basis == "yoy"
            and cell.node_id
            and str(cell.end) == obs.windows[shared_issuer][0]
        ):
            node = result.nodes[cell.node_id]
            if len(node.inputs) == 2:
                obs.prior_end = str(result.nodes[node.inputs[1]].end)


async def _comparison(system: str, case: Row, service: ComparisonService, watermark: int) -> Observation:
    req = ComparisonRequest.model_validate(
        {
            "question": case.get("comparison_question", case["question"]),
            "as_of": case["as_of"],
            "feedback": system == "S5",
            "mode": "model" if system == "S3" else "offline",
            **LIMITS,
        }
    )
    result: ComparisonRecord | Draft
    if system in {"S4", "S5"}:
        result, timing = await service.run(req, watermark)
        service.records.save(result, timing)
        obs = Observation(system, result.status, usage=timing.usage)
        intent, windows = result.intent, result.windows
        events, checks, failures = result.events, result.checks, result.failures
    else:
        budget = RunBudget.start(req, service.provider)
        plan, options = service.prepare(req, watermark)
        intent, windows = plan.intent, list(plan.windows.values())
        if intent.status != "ok":
            from qfin_agent.comparison.workflow import unavailable

            result = unavailable(intent.message)
            obs = Observation(system, "abstain" if intent.status == "unsupported" else "clarify")
            _observe(obs, intent, windows, result, case.get("issuer"))
            return obs
        workflow = ComparisonWorkflow(plan, service.store, budget, options)
        state: ComparisonState = {"results": {}, "excluded": frozenset(), "corrected": False, "events": []}
        state.update(workflow.dispatch(state))
        for assignment in state["pending"]:
            branch = await workflow.issuer(assignment)
            state["results"].update(branch["results"])
            state["events"].extend(branch["events"])
        state.update(workflow.compare(state))
        if system == "S3":
            state = await single_agent(workflow, state)
        result = state["draft"]
        events = state["events"]
        checks = state["verification"].checks if "verification" in state else []
        failures = plan.failures + [r.failure for r in state["results"].values() if r.failure]
        status = "answered"
        if not result.cells or any(c.status == "fail" for c in checks):
            status = "abstain"
        elif failures or result.conclusion.strength == "partial" or result.conclusion.kind == "insufficient":
            status = "partial"
        obs = Observation(system, status, usage=budget.usage())
    _observe(obs, intent, windows, result, case.get("issuer"))
    _evidence(obs, result, service, req, watermark)
    obs.checks = {c.check: c.status for c in checks}
    obs.errors.extend(f"{f.issuer_id}.{f.code}" for f in failures)
    for event in events:
        if event.action in {"retry", "revision", "objection", "decision", "fallback"}:
            obs.counts["retries" if event.action == "retry" else event.action + "s"] += 1
    return obs


async def run_system(
    system: str, case: Row, service: ComparisonService, watermark: int, legacy: EvidenceStore
) -> Observation:
    """Keep even unexpected failures in the denominator. Never publish raw exception text."""
    try:
        if system == "S1":
            return await _investigate(case, legacy)
        return await _comparison(system, case, service, watermark)
    except Exception as exc:
        return Observation(system, "error", errors=[type(exc).__name__])


def _display(value: Decimal, unit: str) -> Decimal:
    step = {"fraction": "0.0001", "times": "0.01", "bps": "0.1", "USD": "1E8"}[unit]
    return value.quantize(Decimal(step), rounding=ROUND_HALF_UP)


def _cells(obs: Observation, label: Row, counts: Counter[str]) -> list[Row]:
    targets = label["s1_values"] if obs.system == "S1" and "s1_values" in label else label["values"]
    differences = []
    for target in targets:
        key = target["issuer"], target["metric"], target["basis"], target["end"]
        got = obs.values.get(key)
        gap = target.get("gap")
        if isinstance(gap, dict):
            gap = gap["code"]
        counts["expected_gaps" if gap else "labelled"] += 1
        if got and got.value is not None:
            counts["published"] += 1
            if not gap:
                counts["covered"] += 1
        if got is None:
            reason = "period" if any(k[:3] == key[:3] for k in obs.values) else "missing"
        elif gap and got.gap == gap:
            counts["correct_gaps"] += 1
            continue
        elif gap or got.value is None:
            reason = "gap"
        elif got.unit != target["unit"]:
            reason = "unit"
        else:
            expected = _display(Decimal(target["value"]), got.unit)
            actual = _display(got.value, got.unit)
            if expected == actual:
                counts["correct"] += 1
                continue
            reason = "sign" if expected * actual < 0 else "value"
        counts[reason + "_errors"] += 1
        differences.append(
            dict(
                key=key,
                reason=reason,
                expected=gap or target.get("value"),
                actual=(got.gap or str(got.value)) if got else None,
                unit=got.unit if got else None,
            )
        )
    return differences


def _bridges(obs: Observation, label: Row, counts: Counter[str]) -> list[str]:
    differences = []
    for expected in label.get("bridges", []):
        identity = expected["kind"], expected["subject"], expected["baseline"]
        bridge = next((b for b in obs.bridges if (b.kind, b.subject, b.baseline) == identity), None)
        targets = expected["rows"] | {"other": expected["other_bps"], "total": expected["total_bps"]}
        actual = (
            ({r.line: r.contribution_bps for r in bridge.rows} | {"other": bridge.other_bps, "total": bridge.total_bps})
            if bridge
            else {}
        )
        counts["labelled_bridge_values"] += len(targets)
        if not bridge or bridge.complete != expected["complete"] or targets.keys() != actual.keys():
            differences.append(".".join(identity))
        for name, number in targets.items():
            if name in actual:
                counts["published_bridge_values"] += 1
                if _display(Decimal(number), "bps") == _display(actual[name], "bps"):
                    counts["correct_bridge_values"] += 1
                else:
                    differences.append(".".join((*identity, name)))
    return differences


def score(obs: Observation, label: Row) -> Row:
    """Score only independently keyed values. Audit all emitted cells for lineage and forbidden substitutions."""
    shared = "s1_values" in label
    counts = obs.counts.copy()
    counts["available"] = sum(v.value is not None for v in obs.values.values())
    counts["substitutions"] = sum(
        v.value is not None and k[1] in label.get("forbidden_metrics", []) for k, v in obs.values.items()
    )
    differences = _cells(obs, label, counts)
    bridges = _bridges(obs, label, counts)
    needed = set(label.get("must_disclose", []))
    missing = sorted(needed - obs.disclosures)
    if obs.challenges < label.get("minimum_challenges", 0):
        missing.append("minimum_challenges")
    required = bool(needed or label.get("minimum_challenges"))
    failures: list[str] = []
    matches = {
        "status": obs.status == label["status"],
        "issuers": set(obs.issuers) == set(label["issuers"]),
        "metrics": set(obs.metrics) == set(label["metrics"]),
        "windows": obs.windows == label["windows"],
        "conditions": sorted(map(canonical, obs.conditions)) == sorted(map(canonical, label.get("conditions", []))),
    }
    if shared:
        issuer = label["issuers"][0]
        matches["issuers"] = issuer in obs.issuers
        matches["windows"] = obs.windows.get(issuer) == label["windows"][issuer] and obs.prior_end == label["prior_end"]
    else:
        if label.get("goal"):
            matches["goal"] = obs.goal == label["goal"] and obs.theme == label.get("theme")
        matches["objective"] = obs.objective == label.get("objective")
        matches["leader"] = obs.leader == label.get("leader") and obs.leaders == label.get("leaders_by_metric", {})
        matches["ranking"] = obs.ranking == label.get("ranking")
        matches["kind"] = obs.kind == label.get("kind")
        if label.get("strength"):
            matches["strength"] = obs.strength == label["strength"]
        if label.get("alternatives"):
            matches["alternatives"] = set(label["alternatives"]) <= set(obs.alternatives)
    failures.extend(k for k, v in matches.items() if not v)
    if not obs.definition:
        failures.append("definition")
    if differences:
        failures.append("cells")
    if bridges:
        failures.append("bridges")
    if missing:
        failures.append("disclosure")
    if counts["substitutions"] or (label["status"] in {"abstain", "clarify"} and counts["available"]):
        failures.append("substitution")
    if (
        counts["available"] != counts["lineage"]
        or counts["bridge_values"] != counts["bridge_lineage"]
        or counts["citations"] != counts["resolved"]
        or counts["future_evidence"]
    ):
        failures.append("evidence")
    if counts["formula_errors"]:
        failures.append("formula")
    if counts["unsupported_claims"] or "fail" in obs.checks.values():
        failures.append("verification")
    if obs.status == "error" or any(e.endswith((".INTERNAL", ".BUDGET")) or e == "duplicate_cell" for e in obs.errors):
        failures.append("error")
    return dict(
        id=label["id"],
        system=obs.system,
        status=obs.status,
        expected_status=label["status"],
        supported=not failures,
        failures=failures,
        errors=obs.errors,
        message=obs.message,
        kind=obs.kind,
        strength=obs.strength,
        leaders_by_metric=obs.leaders,
        matches=matches,
        counts=dict(counts),
        cells=differences,
        bridges=bridges,
        leader=obs.leader,
        ranking=obs.ranking,
        conditions=obs.conditions,
        metrics=obs.metrics,
        issuers=obs.issuers,
        windows=obs.windows,
        disclosures=sorted(obs.disclosures),
        missing=missing,
        required=required,
        qualifications=sorted(obs.qualifications),
        checks=obs.checks,
        usage=obs.usage.model_dump(),
        stratum=label.get("stratum"),
        rank_case="ranking" in label or "leaders_by_metric" in label,
        values_sha256=digest(sorted((*k, v.value, v.unit, v.gap) for k, v in obs.values.items())),
    )


def wilson(successes: int, n: int) -> list[float] | None:
    """Two-sided 95% Wilson score interval, undefined for an empty denominator."""
    if not n:
        return None
    z = 1.959963984540054
    p = successes / n
    center = p + z * z / (2 * n)
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return [round((center + sign * radius) / (1 + z * z / n), 6) for sign in (-1, 1)]


def _rate(hits: int, n: int) -> Row:
    return {"count": hits, "total": n, "wilson95": wilson(hits, n)}


def _clusters(rows: Sequence[Row]) -> dict[str, bool]:
    outcome: dict[str, bool] = {}
    for r in rows:
        key = r["cluster"]
        outcome[key] = outcome.get(key, True) and r["supported"]
    return outcome


def _summary(rows: list[Row]) -> Row:
    totals: Counter[str] = Counter()
    for r in rows:
        totals.update(r["counts"])
    clusters = _clusters(rows)
    required = [r for r in rows if r["required"]]
    clean = [r for r in rows if not r["required"] and r["expected_status"] == "answered"]
    abstain = [r for r in rows if r["expected_status"] == "abstain"]
    ranked = [r for r in rows if r["rank_case"]]
    checked = [r for r in rows if r["checks"]]
    identities = [r for r in checked if r["checks"].get("identity") in {"pass", "fail"}]

    def fraction(num: str, den: str) -> Row:
        return _rate(totals[num], totals[den])

    def matches(key: str, sample: list[Row]) -> Row:
        return _rate(sum(r["matches"][key] for r in sample), len(sample))

    return dict(
        supported=_rate(sum(r["supported"] for r in rows), len(rows)),
        clusters=_rate(sum(clusters.values()), len(clusters)),
        status_counts=dict(Counter(r["status"] for r in rows)),
        failures=dict(Counter(k for r in rows for k in r["failures"])),
        interpretation={k: matches(k, rows) for k in ("issuers", "metrics", "windows", "conditions", "status")},
        correct_published=fraction("correct", "published"),
        coverage=fraction("covered", "labelled"),
        correct_gaps=fraction("correct_gaps", "expected_gaps"),
        correct_bridges=fraction("correct_bridge_values", "published_bridge_values"),
        bridge_coverage=fraction("published_bridge_values", "labelled_bridge_values"),
        lineage=fraction("lineage", "available"),
        bridge_lineage=fraction("bridge_lineage", "bridge_values"),
        citation_resolution=fraction("resolved", "citations"),
        leader=matches("leader", ranked),
        ranking=matches("ranking", ranked),
        correct_abstention=matches("status", abstain),
        required_disclosure=_rate(sum(not r["missing"] for r in required), len(required)),
        false_qualification=_rate(sum(bool(r["qualifications"]) for r in clean), len(clean)),
        identity_pass=_rate(sum(r["checks"]["identity"] == "pass" for r in identities), len(identities)),
        verifier_objections=_rate(sum(bool(r["counts"].get("objections")) for r in checked), len(checked)),
        unsupported_per_100=100 * totals["unsupported_claims"] / totals["claims"] if totals["claims"] else None,
        counts={
            k: totals[k]
            for k in totals.keys()
            | {
                "formula_errors",
                "sign_errors",
                "unit_errors",
                "period_errors",
                "value_errors",
                "future_evidence",
                "unsupported_claims",
                "revisions",
                "withdrawals",
                "retries",
                "objections",
                "fallbacks",
                "decisions",
                "substitutions",
            }
        },
        unlabelled_values=totals["available"] - totals["published"],
        usage={
            k: sum(r["usage"][k] for r in rows) if all(r["usage"][k] is not None for r in rows) else None
            for k in Usage.model_fields
        },
        strata={
            s: _rate(sum(r["supported"] for r in rows if r["stratum"] == s), sum(r["stratum"] == s for r in rows))
            for s in sorted({r["stratum"] for r in rows if r["stratum"]})
        },
    )


def summarize(scores: Sequence[Row]) -> Row:
    systems = {s: [r for r in scores if r["system"] == s] for s in SYSTEMS}
    active = {s: rows for s, rows in systems.items() if rows}
    pairs = {}
    for a, b in combinations(active, 2):
        left, right = _clusters(active[a]), _clusters(active[b])
        if left.keys() != right.keys():
            raise ValueError("Unpaired cluster outcomes.")
        ids = sorted(left)
        pairs[a + "_" + b] = mcnemar([left[k] for k in ids], [right[k] for k in ids])
    result: Row = {
        "systems": {s: _summary(rows) if rows else {"status": "not run"} for s, rows in systems.items()},
        "paired": pairs,
    }
    if "S5" in active:
        full = {r["id"]: r for r in active["S5"]}
        if "S2" in active:
            result["different_cells"] = [
                r["id"] for r in active["S2"] if r["values_sha256"] != full[r["id"]]["values_sha256"]
            ]
        if "S4" in active:
            changed = [r for r in active["S4"] if full[r["id"]]["counts"].get("revisions")]
            result["correction"] = {
                "revised": len(changed),
                "repairs": [r["id"] for r in changed if not r["supported"] and full[r["id"]]["supported"]],
                "harmful": [r["id"] for r in changed if r["supported"] and not full[r["id"]]["supported"]],
                "withdrawals": [
                    r["id"] for r in changed if r["counts"]["available"] > full[r["id"]]["counts"]["available"]
                ],
            }
    return result


async def _run(split: str, systems: list[str], workspace: Path) -> list[Row]:
    groups = [split, "shared"] if split == "dev" else [split]
    cases = {group: _rows(DATA / group / "questions.jsonl") for group in groups}
    observations = []
    with ExitStack() as stack:
        service = ComparisonService(workspace)
        stack.callback(service.store.close)
        watermark = service.store.watermark()
        legacy = EvidenceStore()
        stack.callback(legacy.close)
        if "S1" in systems:
            _load_s1(legacy, service.store, split)
        for group, questions in cases.items():
            for i, case in enumerate(questions.values()):
                shift = i % len(systems)
                for order, system in enumerate(systems[shift:] + systems[:shift]):
                    obs = await run_system(system, case, service, watermark, legacy)
                    observations.append((group, case, order, obs))

    labels = {group: _rows(DATA / group / "labels.jsonl") for group in groups}
    if any(questions.keys() != labels[group].keys() for group, questions in cases.items()):
        raise ValueError("Question and label IDs differ.")
    return [
        score(obs, labels[group][case["id"]])
        | dict(
            split=group,
            cluster=case.get("cluster", case["id"]),
            category=case["category"],
            paraphrase=case.get("paraphrase", False),
            order=order,
        )
        for group, case, order, obs in observations
    ]


def evaluate(split: str, systems: list[str], workspace: Path, output: Path, *, check: bool = False) -> bool:
    """Offline entry point. The CLI verifies the held-out seals before invoking this runner."""
    if split not in {"dev", "heldout"}:
        raise ValueError("Unknown split.")
    selected = [s.upper() for s in systems] or list(OFFLINE)
    if len(set(selected)) != len(selected) or set(selected) - set(SYSTEMS):
        raise ValueError("Unknown or duplicate system.")
    if check and (split != "dev" or set(selected) != set(OFFLINE)):
        raise ValueError("Check requires dev with S1, S2, S4 and S5.")
    if split == "heldout":
        from qfin_agent.evals.seal import require_seal

        require_seal(workspace)
    offline = [s for s in OFFLINE if s in selected]
    if not offline:
        raise ValueError("S3 requires a provider and cannot run offline.")
    scores = asyncio.run(_run(split, offline, workspace))
    summary = {
        "version": FROZEN_VERSION,
        "limits": LIMITS,
        "scoring": "Accuracy covers keyed values only. Other comparison cells receive arithmetic and lineage checks.",
        "input_sha256": {
            f"{group}/{file}": sha256((DATA / group / file).read_bytes()).hexdigest()
            for group in ({split, "shared"} if split == "dev" else {split})
            for file in ("questions.jsonl", "labels.jsonl", "s1.jsonl.gz")
            if (DATA / group / file).is_file()
        },
        "splits": {
            group: summarize([r for r in scores if r["split"] == group])
            for group in sorted({r["split"] for r in scores})
        },
    }
    files = {
        "summary.json": json.dumps(summary, sort_keys=True, indent=2) + "\n",
        "cases.jsonl": "".join(canonical(row) + "\n" for row in scores),
    }
    if check:
        published = DATA / "results"
        if not all((published / k).is_file() and (published / k).read_bytes() == v.encode() for k, v in files.items()):
            return False
        if published.resolve() == output.resolve():
            return True
    output.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (output / name).write_bytes(body.encode())
    return True
