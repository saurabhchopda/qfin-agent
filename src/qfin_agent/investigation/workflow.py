"""One graph per investigation. Only pinned inputs cross graph boundaries."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import TypedDict, cast

from langgraph.graph import END, START, StateGraph

from qfin_agent import __version__
from qfin_agent.data.sessions import session_close
from qfin_agent.evidence import EvidenceStore
from qfin_agent.investigation.agents import Assignment, investigate_task, review
from qfin_agent.investigation.contracts import Event, Investigation, Revision, Task
from qfin_agent.investigation.decisions import PROMPT_VERSION, Branch, Budget, Selection
from qfin_agent.investigation.planning import Plan, propose, research_terms
from qfin_agent.investigation.tools import Snapshot
from qfin_agent.llm import ChatProvider, OpenAIProvider
from qfin_agent.margins import Bridge, MarginComparison
from qfin_agent.questions import interpret
from qfin_agent.runs import (
    Answer,
    AnswerStatus,
    InvestigationRequest,
    RunRecord,
    RunTiming,
    RunVersions,
    digest,
    new_trace_id,
)
from qfin_agent.service import STALE_AFTER, Forecaster, _answer, _judge, _midnight, no_forecaster


class State(TypedDict, total=False):
    tasks: list[Task]
    pending: list[Assignment]
    finished: list[Assignment]
    events: list[Event]
    unresolved: list[str]
    corrected: bool


class Workflow:
    def __init__(self, request: InvestigationRequest, plan: Plan, snapshot: Snapshot | None, budget: Budget):
        self.request = request
        self.plan = plan
        self.snapshot = snapshot
        self.budget = budget

    async def execute(self) -> State:
        graph = StateGraph(State)
        graph.add_node("supervise", self.supervise)
        graph.add_node("specialists", self.specialists)
        graph.add_node("review", self.verify)
        graph.add_node("route_objections", self.revise)
        graph.add_edge(START, "supervise")
        graph.add_conditional_edges("supervise", self.dispatch)
        graph.add_edge("specialists", "review")
        graph.add_conditional_edges("review", self.feedback)
        graph.add_conditional_edges("route_objections", self.dispatch)
        result = await graph.compile().ainvoke({"finished": [], "corrected": False}, config={"recursion_limit": 9})
        return cast(State, result)

    @staticmethod
    def dispatch(state: State) -> str:
        return "specialists" if state["pending"] else END

    def feedback(self, state: State) -> str:
        if (
            not state["corrected"]
            and self.request.feedback
            and any(j.objection and j.task.role == "disclosure" for j in state["pending"])
        ):
            return "route_objections"
        return END

    async def select(self, tasks: list[Task], events: list[Event], previous: list[Assignment]) -> list[Task]:
        if not tasks or self.budget.provider is None or self.budget.tools - self.budget.used < 2:
            return tasks
        menu = {t.task_id: t for t in tasks}
        context: dict[str, object] = {
            "question_terms": research_terms(self.request.question),
            "objectives": [t.model_dump(mode="json") for t in tasks],
            "tool_budget": self.budget.tools - self.budget.used,
            "objections": [j.objection.model_dump() for j in previous if j.objection],
            "requests_explanation": self.plan.interpretation.wants_explanation,
            "issuer": self.snapshot.view.issuer.issuer_id if self.snapshot else None,
            "as_of": self.request.as_of.isoformat(),
            "prior_claims": [j.result.claim.model_dump(mode="json") for j in previous if j.result],
        }
        # No raw user question, holdings, policy or target are sent to a provider.
        supervisor = Branch(self.budget, min(2, max(0, self.budget.calls - self.budget.attempts - 1)), 0)
        selection = await supervisor.decide("supervisor", Selection, context, Selection(task_ids=list(menu)))
        selected = set(selection.task_ids)
        if (
            len(selected) != len(selection.task_ids)
            or selected - menu.keys()
            or (
                not previous
                and (
                    tasks[0].task_id not in selected
                    or any(t.task_id in selected and set(t.depends_on) - selected for t in tasks)
                )
            )
        ):
            supervisor.fallback("supervisor", "Invalid task selection. Using the validated plan.")
            selected = set(menu)
        events.extend(supervisor.events)
        return [t for t in tasks if t.task_id in selected]

    async def assign(self, state: State, tasks: list[Task], previous: list[Assignment]) -> State:
        events = list(state.get("events", []))
        unresolved = list(state.get("unresolved", self.plan.unresolved))
        if not previous and self.request.mode == "model" and self.budget.provider is None:
            events.append(
                Event(role="supervisor", action="fallback", detail="No model provider configured. Used offline rules.")
            )
        selected = await self.select(tasks, events, previous)
        allocations = self.budget.branches(len(selected))
        pending = []
        for task in tasks:
            if task not in selected:
                unresolved.append(f"{task.task_id} was not selected by the supervisor.")
                continue
            if not allocations:
                unresolved.append(f"{task.task_id} needs more tool budget for independent verification.")
                continue
            branch = allocations.pop(0)
            branch.task_id = task.task_id
            before = next((j for j in previous if j.task == task), None)
            job = Assignment(
                task, branch, previous=before.result if before else None, objection=before.objection if before else None
            )
            pending.append(job)
            events.append(
                Event(
                    role="supervisor",
                    action="assignment",
                    task_id=task.task_id,
                    claim_id=job.previous.claim.claim_id if job.previous else None,
                    detail=f"Assigned {task.purpose} to {task.role} for {task.metric.replace('_', ' ')}.",
                )
            )
        return {
            "tasks": state.get("tasks", [j.task for j in pending]),
            "pending": pending,
            "events": events,
            "unresolved": unresolved,
            "corrected": bool(previous),
        }

    async def supervise(self, state: State) -> State:
        return await self.assign(state, self.plan.tasks, [])

    async def revise(self, state: State) -> State:
        disputed = [j for j in state["pending"] if j.objection and j.task.role == "disclosure"]
        return await self.assign(state, [j.task for j in disputed], disputed)

    async def parallel(self, jobs: list[Assignment], work: Callable[[Snapshot, Assignment], Awaitable[None]]) -> None:
        limit = asyncio.Semaphore(self.request.concurrency)

        async def run(job: Assignment) -> None:
            async with limit:
                if self.snapshot:
                    await work(self.snapshot, job)

        await asyncio.gather(*(run(job) for job in jobs))

    async def specialists(self, state: State) -> State:
        jobs = state["pending"]
        await self.parallel(jobs, investigate_task)
        for job in jobs:
            if job.previous:
                job.branch.events.append(
                    Event(
                        role=job.task.role,
                        action="revision",
                        task_id=job.task.task_id,
                        claim_id=job.result.claim.claim_id if job.result else job.previous.claim.claim_id,
                        detail="Submitted new evidence for verification." if job.result else "Withdrew disputed claim.",
                        evidence_ids=job.result.claim.evidence_ids if job.result else [],
                    )
                )
                job.objection = None
        events = [*state["events"], *(e for j in jobs for e in j.branch.events)]
        for job in jobs:
            job.branch.events.clear()
        return {"pending": jobs, "events": events}

    async def verify(self, state: State) -> State:
        jobs = state["pending"]
        await self.parallel(jobs, review)
        return {
            "pending": jobs,
            "finished": [*state["finished"], *jobs],
            "events": [*state["events"], *(e for j in jobs for e in j.branch.events)],
        }

    def compose(self, state: State) -> RunRecord:
        req, plan = self.request, self.plan
        view = self.snapshot.view if self.snapshot else None
        forecast = self.snapshot.forecast if self.snapshot else no_forecaster([], req.as_of)
        events = state["events"]
        jobs = state["finished"]
        unresolved = state["unresolved"]
        accepted = []
        completed: set[str] = set()
        warnings: list[str] = []
        flags: list[str] = []
        limitations = ["Stored point-in-time evidence only. No live market observation."]
        for job in jobs:
            if job.error:
                unresolved.append(f"{job.task.task_id} · {job.error}")
            if not job.verdict or job.verdict.status != "supported" or not job.result:
                continue
            if set(job.task.depends_on) - completed:
                unresolved.append(f"{job.task.task_id} lacks a verified comparison.")
                continue
            completed.add(job.task.task_id)
            accepted.append(job.result)
            if job.task.purpose == "comparison":
                if req.as_of - _midnight(job.task.period_end) > STALE_AFTER and not plan.interpretation.fiscal_year:
                    flags.append("EVIDENCE_STALE")
                    warnings.append(f"The latest eligible period ended {job.task.period_end}. Evidence is stale.")
                if job.contrary:
                    flags.append("EVIDENCE_CONFLICT")
                    warnings.append("Eligible statement cells disagree. The newest eligible observation was used.")
        for job in jobs:
            if job.objection and job.task.task_id not in completed:
                unresolved.append(f"{job.task.task_id} · {job.objection.requirement}")
        if any(t.purpose == "cause" and t.task_id not in completed for t in plan.tasks):
            limitations.append("The evidence does not establish management's explanation for the consolidated margin.")
        if any(t.role == "market" for t in plan.tasks):
            limitations.append("Prices alone cannot establish a filing's impact.")
        comparisons = [r.calculation for r in accepted if isinstance(r.calculation, MarginComparison)]
        primary = comparisons[0] if comparisons else None
        bridge = next(
            (
                r.calculation
                for r in accepted
                if isinstance(r.calculation, Bridge) and primary and r.claim.months == primary.months
            ),
            None,
        )
        if primary:
            answer = _answer(primary, req.question if not plan.refusal else "")
        elif accepted:
            answer = Answer(
                status=AnswerStatus.ANSWERED,
                code=accepted[0].claim.kind,
                headline=accepted[0].claim.assertion,
                detail="Verified against stored evidence.",
            )
        else:
            answer = plan.refusal or Answer(
                status=AnswerStatus.ABSTAIN,
                code="insufficient",
                headline="Insufficient evidence.",
                detail=next(iter(unresolved), "No verified answer is available."),
            )
        if (
            not accepted
            or plan.refusal
            or any(t.purpose == "comparison" and t.task_id not in completed for t in plan.tasks)
        ):
            flags.append("EVIDENCE_ABSTAINED")
        flags = list(dict.fromkeys(flags))
        if req.mode == "offline":
            mode = "offline"
        elif any(e.action == "fallback" for e in events) or not self.budget.attempts:
            mode = "fallback"
            limitations.extend(e.detail for e in events if e.action == "fallback")
        else:
            mode = "live" if isinstance(self.budget.provider, OpenAIProvider) else "scripted"
        contrary = [s.evidence_id for j in jobs for s in j.contrary]
        contrary.extend(i for r in accepted if r.claim.rejects_premise for i in r.claim.evidence_ids)
        sources = {s.evidence_id: s for j in jobs for s in (*j.retrieved, *j.checked)}
        cards = sorted({s.doc_id for s in sources.values() if s.kind != "market"})
        events.append(
            Event(
                role="supervisor",
                action="completion",
                detail=f"Verified {len(accepted)} finding{'s' if len(accepted) != 1 else ''}.",
            )
        )
        audit = Investigation(
            mode=mode,
            snapshot=digest(
                [
                    view.corpus_sha256 if view else None,
                    self.snapshot.bars if self.snapshot else [],
                    forecast.model_version,
                ]
            ),
            tasks=state["tasks"],
            claims=[j.result.claim for j in jobs if j.result],
            verdicts=[j.verdict for j in jobs if j.verdict],
            accepted_ids=[r.claim.claim_id for r in accepted],
            objections=[j.objection for j in jobs if j.objection],
            revisions=[
                Revision(
                    claim_id=j.previous.claim.claim_id, replacement_id=j.result.claim.claim_id if j.result else None
                )
                for j in jobs
                if j.previous
            ],
            sources=list(sources.values()),
            events=events,
            unresolved=list(dict.fromkeys(unresolved)),
            contrary_ids=list(dict.fromkeys(contrary)),
            limitations=list(dict.fromkeys(limitations)),
            calculations={r.claim.calculation_ids[0]: r.calculation for r in accepted if r.calculation},
        )
        versions = RunVersions(
            code=__version__,
            corpus_sha256=view.corpus_sha256 if view else None,
            prompt=PROMPT_VERSION if req.mode == "model" else None,
            language_model=self.budget.provider.model if self.budget.provider else None,
            volatility_model=forecast.model_version,
            policy=req.policy.version,
        )
        return RunRecord(
            run_id="run-" + digest([req, versions, audit, answer])[:16],
            kind="investigation",
            request=req,
            interpretation=plan.interpretation,
            answer=answer,
            comparison=primary,
            competing=comparisons[1:],
            bridge=bridge,
            forecast=forecast,
            versions=versions,
            investigation=audit,
            evidence=[view.card(k) for k in cards] if view else [],
            warnings=list(dict.fromkeys(warnings)),
            review_flags=flags,
            policy=_judge(req, view.issuer.issuer_id if view else None, flags),
        )


async def investigate(
    req: InvestigationRequest, store: EvidenceStore, provider: ChatProvider | None, forecaster: Forecaster
) -> tuple[RunRecord, RunTiming]:
    started, clock, trace_id = datetime.now(UTC), time.perf_counter(), new_trace_id()
    req = req.model_copy(deep=True)  # Isolate nested portfolio holdings before the first await.
    initial = interpret(req.question, store.issuers(), req.issuer)
    snapshot = None
    view = None
    last = None
    if initial.issuer:
        with store.transaction():
            view = store.view(initial.issuer, req.as_of)
            bars = tuple(b for b in store.bars(initial.issuer.issuer_id, req.as_of) if session_close(b) <= req.as_of)
        last = bars[-1].timestamp.date() if bars else None
        snapshot = Snapshot(view, bars, forecaster(bars, req.as_of))
    plan = propose(req.question, initial, view, last)
    budget = Budget.start(req, provider, clock)
    graph = Workflow(req, plan, snapshot, budget)
    record = graph.compose(await graph.execute())
    return record, RunTiming(
        trace_id=trace_id,
        started_at=started,
        duration_ms=round((time.perf_counter() - clock) * 1000, 3),
        usage=budget.usage(),
    )
