"""Specialist decisions and independent re-verification of primary evidence."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from decimal import Decimal

from qfin_agent.evidence.bundle import CONCEPTS
from qfin_agent.investigation.contracts import Event, Objection, Source, Status, Task, Verdict
from qfin_agent.investigation.decisions import Branch, Choice, Critique
from qfin_agent.investigation.tools import (
    Result,
    Snapshot,
    calculate,
    cells,
    cite,
    direction,
    matches_scope,
    passage_problem,
    relevant,
    source_for,
)
from qfin_agent.margins import Bridge, MarginComparison, MarginError
from qfin_agent.rag.retriever import Passage


@dataclass
class Assignment:
    task: Task
    branch: Branch
    previous: Result | None = None
    objection: Objection | None = None
    result: Result | None = None
    verdict: Verdict | None = None
    error: str = ""
    contrary: list[Source] = field(default_factory=list)
    checked: list[Source] = field(default_factory=list)
    retrieved: list[Source] = field(default_factory=list)


def _context(sources: list[Source]) -> list[dict[str, str]]:
    # Do not include document URLs, provenance notes, user account data or raw provider output.
    return [dict(id=s.evidence_id, scope=s.scope, text=s.text[:1500]) for s in sources]


async def investigate_task(snapshot: Snapshot, job: Assignment) -> None:
    task, branch = job.task, job.branch
    context: dict[str, object] = {"task": task.model_dump(mode="json"), "issuer": snapshot.view.issuer.issuer_id}
    excluded: list[str] = []
    if job.previous and job.objection:
        context["disputed_claim"] = job.previous.claim.model_dump(mode="json")
        context["requirement"] = job.objection.requirement
        excluded = job.previous.claim.evidence_ids
    if task.role == "disclosure":
        first = Choice(action="scoped_search" if excluded else "search")
        tools = ["scoped_search"] if excluded else ["search", "scoped_search"]
    elif task.role == "statements":
        first = Choice(action="compare" if task.purpose == "comparison" else "bridge")
        tools = [first.action]
    else:
        first = Choice(action="close" if task.metric == "close" else "volatility")
        tools = [first.action]
    if task.role != "disclosure" and branch.tools >= 3:
        tools.append("inspect")
    context["allowed"] = [*tools, "withdraw"]
    seen: set[str] = set()
    hits: list[Passage] = []
    result: Result | None = None
    default = first
    while True:
        if time.perf_counter() >= branch.budget.deadline:
            job.error = "Investigation deadline reached."
            return
        choice = await branch.decide(task.role, Choice, context, default)
        if choice.action in seen:
            job.error = "Stopped a repeated tool request."
            return
        if choice.action == "withdraw":
            job.error = "The specialist withdrew the finding."
            return
        if choice.action == "cite":
            if hits:
                chosen = next((p for p in hits if p.passage_id == choice.evidence_id), None)
                result = cite(snapshot, task, chosen, job.previous is not None) if chosen else None
            elif choice.evidence_id is not None:
                result = None
            if result is None:
                job.error = "Rejected a citation outside the assigned tool results."
                return
            job.result = result
            branch.events.append(
                Event(
                    role=task.role,
                    action="selection",
                    task_id=task.task_id,
                    detail="Selected primary evidence.",
                    claim_id=result.claim.claim_id,
                    evidence_ids=result.claim.evidence_ids,
                )
            )
            return
        if choice.action not in tools or choice.evidence_id is not None or branch.tools <= 1:
            job.error = "Rejected an unavailable tool or invalid argument."
            return
        seen.add(choice.action)
        if choice.action == "inspect":
            if task.role == "market":
                try:
                    inspected = [snapshot.market(task.model_copy(update={"metric": "close"}))]
                except ValueError as exc:
                    inspected = []
                    job.error = str(exc)
            else:
                inspected = [
                    source_for(f)
                    for concept in CONCEPTS
                    for f in snapshot.view.fact(concept, task.months, task.period_end)[:3]
                ]
            branch.tool(task.role, "Inspect current source inputs.", [s.evidence_id for s in inspected])
            if not inspected:
                job.error = job.error or "No matching source inputs."
                return
            job.retrieved.extend(inspected)
            context["inputs"] = _context(inspected)
            tools.remove("inspect")
            context["allowed"] = [*tools, "withdraw"]
            continue
        if choice.action in ("search", "scoped_search"):
            query, hits = snapshot.search(task, choice.action == "scoped_search", excluded)
            branch.tool(
                task.role,
                f"{choice.action} · {query} · {task.months} months ended {task.period_end}",
                [p.passage_id for p in hits],
            )
            if not hits:
                job.error = f"No matching {task.metric.replace('_', ' ')} disclosure for this period."
                return
            sources = [source_for(p) for p in hits]
            job.retrieved.extend(sources)
            context["results"] = _context(sources)
            default = Choice(action="cite", evidence_id=hits[0].passage_id)
            tools = ["scoped_search"] if branch.tools > 1 and choice.action == "search" else []
        else:
            branch.tool(task.role, f"{choice.action} · {task.metric} · {task.period_end}", [])
            try:
                result = calculate(snapshot, task)
            except MarginError as exc:
                job.error = exc.reason
                return
            except ValueError as exc:
                job.error = str(exc)
                return
            context["results"] = _context(result.sources)
            context["computed"] = result.claim.assertion
            default = Choice(action="cite")
            tools = []
        context["allowed"] = [*tools, "cite", "withdraw"]
        context["citation"] = "Supply one returned id." if hits else "Cite the entire calculation without an id."


def _reopen(snapshot: Snapshot, job: Assignment, result: Result) -> tuple[Status, str]:
    """Re-read by ID. Factual vetoes are binding even if the model accepts the claim."""
    task, claim = job.task, result.claim
    if claim.subject != snapshot.view.issuer.issuer_id or (claim.metric, claim.period_end, claim.months) != (
        task.metric,
        task.period_end,
        task.months,
    ):
        return "contradicted", "Issuer, metric or period does not match the assignment."
    if task.role == "disclosure":
        passages = snapshot.passages(task)
        matches = [p for p in passages if p.passage_id in claim.evidence_ids]
        if len(matches) != 1:
            return "insufficient", "The citation does not uniquely identify an eligible passage."
        primary = matches[0]
        job.checked = [source_for(primary)]
        others = [p for p in passages if p != primary and relevant(task, p) and matches_scope(task, p)]
        job.checked.extend(source_for(p) for p in others)
        if task.purpose == "cause":
            comparison = snapshot.comparison(task)
            job.checked.extend(source_for(f) for f in cells(snapshot.view, [o.fact_id for o in comparison.operands]))
        if problem := passage_problem(snapshot, task, primary):
            return ("contradicted" if "conflict" in problem else "insufficient"), problem
        if cite(snapshot, task, primary, job.previous is not None).claim != claim:
            return "contradicted", "The interpretation does not match the reopened passage."
        job.contrary = [
            source_for(p) for p in others if direction(p.text) and direction(p.text) != direction(primary.text)
        ]
        if job.contrary:
            return "insufficient", "Eligible passages disagree on direction. Recheck the scope and fiscal period."
    else:
        fresh = calculate(snapshot, task)
        job.checked = fresh.sources
        if fresh != result:
            return "contradicted", "The result could not be reproduced from the primary inputs."
        if isinstance(fresh.calculation, Bridge) and abs(fresh.calculation.residual_bps) > Decimal("1e-18"):
            return "contradicted", "Reported gross margin and expenses do not reconcile to operating income."
        if isinstance(fresh.calculation, MarginComparison):
            for operand in fresh.calculation.operands:
                options = snapshot.view.fact(operand.concept, operand.months, operand.period_end, operand.scope)
                job.contrary.extend(
                    source_for(f)
                    for f in options
                    if (f.amount, f.currency) != (operand.value * operand.scale, operand.currency)
                )
            job.checked.extend(job.contrary)
    return "supported", "Reopened eligible evidence and checked the requested period, scope and movement."


async def review(snapshot: Snapshot, job: Assignment) -> None:
    result = job.result
    if result is None:
        return
    branch, task = job.branch, job.task
    claim = result.claim
    try:
        status, reason = _reopen(snapshot, job, result)
    except (ValueError, MarginError):
        status, reason = "insufficient", "No consistent primary evidence could be reopened."
    checked = [s.evidence_id for s in job.checked]
    branch.tool("reviewer", "Reopen sources and check counterevidence.", checked, claim.claim_id)
    default = Critique(claim_id=claim.claim_id, status=status, issue="none" if status == "supported" else "evidence")
    critique = await branch.decide(
        "reviewer",
        Critique,
        {
            "claim": claim.model_dump(mode="json"),
            "assignment": task.model_dump(mode="json"),
            "primary_sources": _context(job.checked),
        },
        default,
    )
    if critique.claim_id != claim.claim_id or (critique.status == "supported") != (critique.issue == "none"):
        branch.fallback("reviewer", "Rejected mismatched critique. Used primary-source checks.")
    elif status == "supported" and critique.status != "supported":
        status, reason = "insufficient", f"Reviewer requested stronger evidence for {critique.issue}."
    job.verdict = Verdict(claim_id=claim.claim_id, status=status, reason=reason, checked_ids=checked)
    branch.events.append(
        Event(
            role="reviewer",
            action="verification",
            task_id=task.task_id,
            claim_id=claim.claim_id,
            detail=f"{status.capitalize()}. {reason}",
            evidence_ids=checked,
        )
    )
    if status != "supported":
        job.objection = Objection(claim_id=claim.claim_id, requirement=reason)
        branch.events.append(
            Event(
                role="reviewer",
                action="objection",
                task_id=task.task_id,
                claim_id=claim.claim_id,
                detail=reason,
                evidence_ids=claim.evidence_ids,
            )
        )
