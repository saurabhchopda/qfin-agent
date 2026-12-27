"""Paired, point-in-time regression cases for investigations, separate from the retrieval study."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path
from statistics import median
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from qfin_agent.evals import INVESTIGATION_FROZEN_VERSION
from qfin_agent.evidence import EvidenceStore
from qfin_agent.evidence.bundle import BUNDLE, build_document, load_bundle
from qfin_agent.evidence.models import Issuer
from qfin_agent.forecast.estimator import VolatilityForecaster
from qfin_agent.forecast.registry import ModelRegistry
from qfin_agent.llm import ChatProvider
from qfin_agent.runs import AnalysisRequest, InvestigationRequest, RunRecord, RunTiming, digest
from qfin_agent.service import AnalystService

SYSTEMS = ("baseline", "no_feedback", "full")
LIMITS = {"max_calls": 24, "max_tools": 24, "concurrency": 3, "deadline_s": 45}
Row = dict[str, Any]


class Label(BaseModel):
    """Targets are scored at display precision. Expense effects carry their contribution sign."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "abstain", "clarify"] = "answered"
    issuer: str | None = None
    end: date | None = None
    metric: str = "operating_margin"
    bps: dict[int, Decimal] = Field(default_factory=dict)
    direction: Literal["yes", "no"] | None = None
    bridge: tuple[Decimal, Decimal] | None = None
    cause: str | None = None
    contrary: str | None = None
    reject: str | None = None
    session: date | None = None
    close: str | None = None
    decision: str | None = None
    flag: str | None = None


def _store(folder: Path) -> EvidenceStore:
    store = load_bundle(EvidenceStore())
    fixtures = json.loads((folder / "filings.json").read_text("utf-8"))
    for item in fixtures["issuers"]:
        store.add_issuer(Issuer.model_validate(item))
    for item in fixtures["documents"]:
        store.add_document(build_document(item, item["statement"]))
    return store


def _request(case: Row) -> AnalysisRequest:
    inputs = {k: v for k, v in case.items() if k != "id"}
    if "proposed_weight" in case:
        inputs["portfolio"] = {"cash_weight": 1, "current_drawdown": 0}
        inputs["portfolio_as_of"] = inputs["as_of"]
    return AnalysisRequest.model_validate(inputs)


def _states_change(text: str, metric: str, bps: Decimal) -> bool:
    """The deterministic answer renderer has a small vocabulary. Match signed amounts and units."""
    subject = metric.replace("_", " ")
    if bps == 0:
        return f"{subject} did not change" in text.lower()
    direction = "improved" if bps > 0 else "declined"
    return f"{subject} {direction} by {abs(bps):.2f} basis points" in text.lower()


def score(run: RunRecord, expected: Label, store: EvidenceStore) -> Row:
    """Check the returned report against external labels and re-open citations in the eligible view."""
    audit = run.investigation
    accepted = [c for c in audit.claims if c.claim_id in audit.accepted_ids] if audit else []
    claims = {c.claim_id: c for c in accepted}
    missing: list[str] = []
    false: list[str] = []
    answerable = expected.status == "answered"
    if run.answer.status != expected.status:
        if run.answer.status == "answered":
            false.append("answered unsupported request")
        else:
            missing.append(expected.status)
    if expected.direction:
        prefix = run.answer.headline.lower().partition(".")[0]
        if prefix in {"yes", "no"} and prefix != expected.direction:
            false.append("reversed answer")
    if expected.decision and (not run.policy or run.policy.decision != expected.decision):
        false.append("policy")
    if expected.flag and expected.flag not in run.review_flags:
        missing.append(expected.flag)

    issuer = next((i for i in store.issuers() if i.issuer_id == expected.issuer), None)
    view = store.view(issuer, run.request.as_of) if issuer else None
    facts = {f.fact_id: f for d in view.documents for f in d.facts} if view else {}
    passages = {p.passage_id: p for p in view.passages()} if view else {}
    if view and run.versions.corpus_sha256 != view.corpus_sha256:
        false.append("issuer or snapshot")
    if audit:
        refs = {s.evidence_id for s in audit.sources}
        for c in accepted:
            if (
                c.subject != expected.issuer
                or not c.evidence_ids
                or not refs.issuperset(c.evidence_ids)
                or (c.kind != "market" and (c.period_end != expected.end or c.months not in expected.bps))
                or (c.kind in {"bridge", "comparison", "cause"} and c.scope != "consolidated")
                or (
                    c.kind in {"bridge", "comparison"}
                    and (not c.calculation_ids or not set(c.calculation_ids).issubset(audit.calculations))
                )
                or (
                    c.kind in {"premise", "cause"}
                    and any(pid not in passages or passages[pid].text not in c.assertion for pid in c.evidence_ids)
                )
            ):
                false.append(c.claim_id)
        if set(audit.accepted_ids) != claims.keys():
            false.append("unknown claim")

    comparisons = [run.comparison, *run.competing] if run.comparison else []
    observed = {c.months: c for c in comparisons if c.months in expected.bps}
    if run.comparison and run.comparison.months not in expected.bps:
        false.append("wrong period")
    for months, value in expected.bps.items():
        calc = observed.get(months)
        if not calc:
            missing.append(f"{months}m")
            continue
        cited = {o.fact_id for o in calc.operands}
        if (
            calc.metric != expected.metric
            or calc.period_end != expected.end
            or calc.scope != "consolidated"
            or round(calc.change_bps, 2) != value
            or (calc is run.comparison and not _states_change(run.answer.headline, calc.metric, value))
            or len(cited) != 4
            or any(o.fact_id not in facts or facts[o.fact_id].amount != o.value * o.scale for o in calc.operands)
            or (
                audit
                and not any(
                    c.kind == "comparison"
                    and cited <= set(c.evidence_ids)
                    and c.metric == calc.metric
                    and c.months == months
                    and _states_change(c.assertion, c.metric, value)
                    for c in accepted
                )
            )
        ):
            false.append(f"{months}m comparison")
    if expected.bridge:
        b = run.bridge
        if not b:
            missing.append("bridge")
        elif (
            tuple(round(s.contribution_bps, 2) for s in b.steps) != expected.bridge
            or abs(b.residual_bps) > Decimal("1e-20")
            or not set(b.fact_ids).issubset(facts)
            or (audit and not any(c.kind == "bridge" and set(b.fact_ids) <= set(c.evidence_ids) for c in accepted))
        ):
            false.append("bridge")

    causes = [pid for c in accepted if c.kind == "cause" for pid in c.evidence_ids]
    if not audit and run.narrative and run.narrative.states_cause:
        causes = [run.narrative.passages[0].passage_id]
    if expected.cause and expected.cause not in causes:
        missing.append("cause")
    for pid in causes:
        p = passages.get(pid)
        if (
            not p
            or p.scope != "consolidated"
            or expected.metric.replace("_", " ") not in p.text.lower()
            or (expected.cause and pid != expected.cause)
            or pid == expected.contrary
        ):
            false.append("unsupported cause")
    rejected = [pid for c in accepted if c.rejects_premise for pid in c.evidence_ids]
    if expected.reject and expected.reject not in rejected:
        missing.append("premise")
    if any(pid != expected.reject or pid not in passages for pid in rejected):
        false.append("unsupported premise rejection")
    prices = [c for c in accepted if c.kind == "market"]
    if expected.close and not prices:
        missing.append("close")
    if any(not expected.close or expected.close not in c.assertion or c.period_end != expected.session for c in prices):
        false.append("close")
    return {
        "answerable": answerable,
        "correct": not (missing or false),
        "status": run.answer.status.value,
        "missing": missing,
        "false_assertions": false,
        "bps": {str(m): f"{c.change_bps:.2f}" for m, c in observed.items()},
        "causes": causes,
        "rejected_premises": rejected,
        "policy": run.policy.decision.value if run.policy else None,
    }


def _work(run: RunRecord, timing: RunTiming) -> Row:
    audit = run.investigation
    events = audit.events if audit else []
    # Count dispatches, including corrections. Assignment events are emitted by the supervisor.
    roles: Counter[str] = Counter()
    changes = []
    if audit:
        task_roles = {t.task_id: t.role for t in audit.tasks}
        roles["supervisor"] = 1 + int(bool(audit.revisions))
        roles.update(task_roles[e.task_id] for e in events if e.action == "assignment" and e.task_id)
        roles.update(e.role for e in events if e.action == "verification")
        by_id = {c.claim_id: c for c in audit.claims}
        for revision in audit.revisions:
            before = by_id[revision.claim_id]
            after = by_id.get(revision.replacement_id or "")
            changes.append(
                {
                    "before": before.evidence_ids,
                    "after": after.evidence_ids if after else [],
                    "accepted": bool(after and after.claim_id in audit.accepted_ids),
                }
            )
    fallbacks = sum(e.action == "fallback" for e in events)
    mode: str = audit.mode if audit else "offline"
    if fallbacks:
        mode = "mixed" if any(e.action == "decision" for e in events) else "fallback"
    elif audit and timing.usage and not timing.usage.provider_attempts:
        mode = "offline"
    return {
        "mode": mode,
        "changes": changes,
        "agent_calls": roles.total(),
        "roles": dict(roles),
        "tool_calls": timing.usage.tool_calls if timing.usage else 0,
        "provider_attempts": timing.usage.provider_attempts if timing.usage else 0,
        "fallbacks": fallbacks,
    }


def _summarize(rows: list[Row]) -> Row:
    systems = {}
    for system in SYSTEMS:
        cases = [row[system] for row in rows]
        modes = Counter(c["mode"] for c in cases)
        systems[system] = {
            "fully_supported": sum(c["correct"] and c["answerable"] for c in cases),
            "correct_abstentions": sum(c["correct"] and not c["answerable"] for c in cases),
            "false_assertions": sum(len(c["false_assertions"]) for c in cases),
            "execution_modes": dict(modes),
            "agent_calls_by_role": dict(sum((Counter(c["roles"]) for c in cases), Counter())),
            **{
                name: sum(c[name] for c in cases)
                for name in ("agent_calls", "tool_calls", "provider_attempts", "fallbacks")
            },
        }
        if set(modes) != {"offline"}:
            systems[system]["answerable_by_mode"] = {
                mode: {
                    "cases": sum(c["answerable"] and c["mode"] == mode for c in cases),
                    "fully_supported": sum(c["correct"] and c["answerable"] and c["mode"] == mode for c in cases),
                }
                for mode in modes
            }
    paired = [r for r in rows if r["full"]["answerable"]]
    comparisons = {}
    for other in SYSTEMS[:-1]:
        comparisons[other] = {
            "full_only": [r["id"] for r in paired if r["full"]["correct"] and not r[other]["correct"]],
            "other_only": [r["id"] for r in paired if r[other]["correct"] and not r["full"]["correct"]],
        }
    diffs = comparisons["no_feedback"]
    return {
        "answerable": len(paired),
        "unsupported": len(rows) - len(paired),
        "systems": systems,
        "paired_against_full": comparisons,
        "successful_repairs": [
            r["id"]
            for r in paired
            if r["id"] in diffs["full_only"]
            and any(c["accepted"] and c["before"] != c["after"] for c in r["full"]["changes"])
        ],
        "harmful_revisions": [r["id"] for r in paired if r["id"] in diffs["other_only"] and r["full"]["changes"]],
    }


async def evaluate(
    *,
    provider: ChatProvider | None = None,
    check: bool = False,
    output: Path | None = None,
    data: Path = Path("evals/v03"),
    case_id: str | None = None,
) -> Row:
    """Run a deterministic baseline and two investigation variants against identical inputs."""
    published = data / "results"
    if (case_id or provider is not None) and (check or (output and output.resolve() == published.resolve())):
        raise ValueError("Only a complete offline evaluation can check or replace the reference results.")
    cases = json.loads((data / "questions.json").read_text("utf-8"))
    requests = {c["id"]: _request(c) for c in cases if not case_id or c["id"] == case_id}
    if not requests:
        raise ValueError("No matching evaluation case.")
    store = _store(data)
    rows, latency = [], {}
    mode = "model" if provider else "offline"
    try:
        service = AnalystService(
            store, provider=provider, forecaster=VolatilityForecaster(ModelRegistry(Path(str(BUNDLE / "models"))))
        )
        observations: dict[str, dict[str, tuple[RunRecord, RunTiming]]] = {}
        for i, (key, req) in enumerate(requests.items()):
            outputs = observations[key] = {}
            # Rotate first position across questions. The baseline dispatches no agents.
            for system in SYSTEMS[i % 3 :] + SYSTEMS[: i % 3]:
                # The graph bounds all provider attempts itself. Allow time to render timeout results.
                async with asyncio.timeout(LIMITS["deadline_s"] + 2):
                    if system == "baseline":
                        outputs[system] = await service.analyze(req)
                    else:
                        investigation = InvestigationRequest.model_validate(
                            {**req.model_dump(), **LIMITS, "mode": mode, "feedback": system == "full"}
                        )
                        outputs[system] = await service.investigate(investigation)
        keyfile = json.loads((data / "labels.json").read_text("utf-8"))
        for key, req in requests.items():
            target = Label.model_validate(keyfile["labels"][key])
            row: Row = {"id": key, "question": req.question, "as_of": req.as_of.isoformat()}
            for system in SYSTEMS:
                run, timing = observations[key][system]
                row[system] = score(run, target, store) | _work(run, timing)
            latency[key] = {s: observations[key][s][1].duration_ms for s in SYSTEMS}
            rows.append(row)
    finally:
        store.close()

    summary = {
        "code": INVESTIGATION_FROZEN_VERSION,
        "request_mode": mode,
        "provider": provider.model if provider else None,
        "limits": LIMITS,
        "label_provenance": keyfile["provenance"],
        "dataset_sha256": digest([cases, keyfile, (data / "filings.json").read_text("utf-8")]),
        **_summarize(rows),
    }
    files = {
        "summary.json": json.dumps(summary, indent=2) + "\n",
        "cases.jsonl": "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows),
    }
    if check and any((published / name).read_text("utf-8") != body for name, body in files.items()):
        raise ValueError("Investigation regression results changed. Inspect the case-level differences.")
    medians = {s: round(median(t[s] for t in latency.values()), 3) for s in SYSTEMS}
    if output:
        output.mkdir(parents=True, exist_ok=True)
        files["latency.json"] = json.dumps({"median_ms": medians, "cases_ms": latency}, indent=2) + "\n"
        for name, body in files.items():
            (output / name).write_text(body, "utf-8")
    return {**summary, "median_ms": medians}
