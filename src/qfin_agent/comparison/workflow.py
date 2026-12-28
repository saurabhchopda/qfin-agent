"""A bounded comparison graph. Branches own their allocations until the join."""

from __future__ import annotations

import operator
import time
from dataclasses import dataclass, replace
from typing import Annotated, Literal, TypedDict, cast

import structlog
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import Field

from qfin_agent.comparison.budget import BudgetExceeded, RunBudget, Share
from qfin_agent.comparison.challenge import challenge
from qfin_agent.comparison.contracts import (
    ChallengeTest,
    CommentaryResult,
    ComparisonEvent,
    ComparisonObjection,
    ComparisonPlan,
    ComparisonRequest,
    Conclusion,
    Draft,
    IssuerFailure,
    IssuerResult,
    LineTask,
    Verification,
)
from qfin_agent.comparison.engine import build_draft, issuer_result, needs_two_points
from qfin_agent.comparison.verify import verify
from qfin_agent.financials.contracts import PassageRow
from qfin_agent.financials.panel import FinancialPanel
from qfin_agent.financials.registry import ConceptMap
from qfin_agent.financials.store import FinancialStore
from qfin_agent.investigation.contracts import Record

logger = structlog.get_logger(__name__)


class ResearchSelection(Record):
    task_ids: list[str] = Field(max_length=4)


class ChallengeSelection(Record):
    emphasize: list[ChallengeTest]


class Verdict(Record):
    claim_id: str
    status: Literal["supported", "related", "withdrawn"]
    issue: Literal["none", "scope", "conflict", "irrelevant", "unsupported"]


class CommentaryReview(Record):
    verdicts: list[Verdict]


@dataclass(frozen=True)
class Options:
    request: ComparisonRequest
    panels: dict[str, FinancialPanel]
    concepts: ConceptMap


@dataclass(frozen=True)
class Assignment:
    key: str
    share: Share
    task: LineTask | None = None


class ComparisonState(TypedDict, total=False):
    results: Annotated[dict[str, IssuerResult], operator.or_]
    commentary: Annotated[dict[str, CommentaryResult], operator.or_]
    events: Annotated[list[ComparisonEvent], operator.add]
    pending: list[Assignment]
    draft: Draft
    verification: Verification
    corrected: bool
    excluded: frozenset[str]
    disputed: dict[str, LineTask]


def unavailable(message: str) -> Draft:
    return Draft(
        [],
        {},
        {},
        [],
        [],
        [],
        Conclusion(kind="insufficient", headline=message, detail="No verified comparison is available."),
    )


class ComparisonWorkflow:
    def __init__(self, plan: ComparisonPlan, store: FinancialStore, budget: RunBudget, options: Options):
        self.plan, self.store, self.budget, self.options = plan, store, budget, options
        self.reserve = min(12, options.request.max_tools // 4)
        self.passages: dict[str, list[PassageRow]] = {}
        self.two_point = False

    def dispatch(self, state: ComparisonState) -> ComparisonState:
        del state
        keys = sorted(self.plan.windows)
        if "inventory_turnover" in self.plan.metrics:
            self.two_point = any(needs_two_points(self.options.panels[k], self.plan.windows[k]) for k in keys)
        shares = self.budget.shares(len(keys), reserve_tools=self.reserve, cap=0)
        return {"pending": [Assignment(k, s) for k, s in zip(keys, shares, strict=True)]}

    async def issuer(self, state: Assignment) -> ComparisonState:
        item = state
        key, share = item.key, item.share
        share.node, share.issuer_id = "issuer", key
        try:
            share.tool("system", "Calculate the aligned financial panel.", [key])
            result = issuer_result(self.options.panels[key], self.plan, two_point=self.two_point)
        except Exception as exc:
            logger.error("issuer_failed", issuer=key, error_type=type(exc).__name__)
            code = "BUDGET" if isinstance(exc, BudgetExceeded) else "INTERNAL"
            result = IssuerResult(
                key, None, [], {}, [], IssuerFailure(issuer_id=key, code=code, detail="Could not calculate this panel.")
            )
        return {"results": {key: result}, "events": share.events}

    def compare(self, state: ComparisonState) -> ComparisonState:
        if not state["corrected"]:
            for item in state["pending"]:
                self.budget.absorb(item.share)
        draft = build_draft(self.plan, state["results"], exclude=state["excluded"])
        return {"draft": draft}

    def menu(self, state: ComparisonState) -> list[LineTask]:
        if state["corrected"]:
            return list(state["disputed"].values())
        if not self.options.request.commentary or not self.plan.intent.wants_explanation:
            return []
        draft = state["draft"]
        keys = [r.issuer_id for table in draft.rankings if table.primary for r in table.rows if r.position][:2]
        tasks = []
        for b in draft.bridges:
            if b.kind != "over_time" or (keys and b.subject not in keys):
                continue
            key = b.subject
            panel = self.options.panels[key]
            refs = [ref.accession for end in self.plan.windows[key].quarter_ends[-4:] if (ref := panel.filing_for(end))]
            self.passages[key] = self.store.passages(panel.entity.cik, refs, self.plan.as_of, self.plan.watermark)
            if self.passages[key]:
                for row in sorted(b.rows, key=lambda r: -abs(r.contribution_bps))[:2]:
                    if abs(row.contribution_bps) >= 25:
                        tasks.append(LineTask(f"{key}.{row.line}", key, row.line, refs))
        return tasks

    async def supervise(self, state: ComparisonState) -> ComparisonState:
        menu = self.menu(state)
        if not menu:
            return {"pending": []}
        share = self.budget.shares(1, reserve_calls=4, cap=2)[0]
        share.node = "supervise"
        ids = [t.task_id for t in menu]
        default = ResearchSelection(task_ids=ids[:4])
        selected = await share.decide(
            "supervisor", ResearchSelection, {"task_ids": ids, "leader": state["draft"].conclusion.leader}, default
        )
        if (
            not selected.task_ids
            or set(selected.task_ids) - set(ids)
            or len(set(selected.task_ids)) != len(selected.task_ids)
        ):
            share.fallback("supervisor", "Invalid task selection.")
            selected = default
        self.budget.absorb(share)
        tasks = sorted([t for t in menu if t.task_id in selected.task_ids], key=lambda t: t.task_id)
        shares = self.budget.shares(len(tasks), reserve_calls=4, reserve_tools=self.reserve)
        pending = [Assignment(t.issuer_id, s, t) for t, s in zip(tasks, shares, strict=True)]
        return {"pending": pending, "events": share.events}

    async def commentary(self, state: Assignment) -> ComparisonState:
        item = state
        task, share = item.task, item.share
        if task is None:
            return {"commentary": {}}
        share.node, share.issuer_id = "commentary", item.key
        try:
            from qfin_agent.comparison.commentary import research_line

            if time.perf_counter() >= self.budget.deadline - 5:
                raise TimeoutError
            result = await research_line(task, share, self.options.panels[item.key], self.passages[item.key])
        except Exception as exc:
            logger.error("disclosure_failed", issuer=item.key, error_type=type(exc).__name__)
            share.fallback("disclosure", type(exc).__name__)
            result = CommentaryResult(task, None, [], type(exc).__name__)
        return {"commentary": {task.task_id: result}, "events": share.events}

    async def challenge(self, state: ComparisonState) -> ComparisonState:
        for item in state["pending"]:
            self.budget.absorb(item.share)
        draft = challenge(self.plan, state["draft"], state["results"])
        claims = []
        cards = {}
        for _, result in sorted(state["commentary"].items()):
            if result.claim and result.task.issuer_id not in state["excluded"]:
                claims.append(result.claim)
                cards.update({p.passage_id: p for p in result.passages})
        draft = replace(draft, claims=claims, passages=cards)
        share = self.budget.shares(1, reserve_calls=2, cap=2)[0]
        share.node = "challenge"
        if draft.conclusion.leader:
            menu = [c.test for c in draft.challenges]
            chosen = await share.decide(
                "challenger",
                ChallengeSelection,
                {"leader": draft.conclusion.leader, "tests": menu},
                ChallengeSelection(emphasize=[]),
            )
            if set(chosen.emphasize) - set(menu):
                share.fallback("challenger", "Unknown challenge.")
            else:
                draft = replace(
                    draft, challenges=sorted(draft.challenges, key=lambda c: c.test not in chosen.emphasize)
                )
        self.budget.absorb(share)
        return {"draft": draft, "events": share.events}

    async def check(self, state: ComparisonState) -> ComparisonState:
        share = self.budget.shares(1, cap=2)[0]
        share.node = "verify"
        share.tool("reviewer", "Reopen evidence and independently verify the draft.", [])
        draft = state["draft"]
        checked = verify(draft, self.plan, self.store, self.options.concepts)
        objections = list(checked.objections)
        menu = {c.claim_id: c for c in draft.claims if c.kind == "commentary"}
        if menu:
            claims = [
                {
                    "id": k,
                    "quote": c.text,
                    "status": c.status,
                    "evidence": [draft.passages[p].text for p in c.passage_ids],
                }
                for k, c in menu.items()
            ]
            review = await share.decide("reviewer", CommentaryReview, {"claims": claims}, CommentaryReview(verdicts=[]))
            ids = [v.claim_id for v in review.verdicts]
            if set(ids) - menu.keys() or len(set(ids)) != len(ids):
                share.fallback("reviewer", "Unknown or duplicate claim.")
            else:
                order = ["withdrawn", "related", "supported"]
                for v in review.verdicts:
                    if order.index(v.status) < order.index(menu[v.claim_id].status):
                        menu[v.claim_id] = menu[v.claim_id].model_copy(update={"status": v.status})
                draft = replace(draft, claims=[menu.get(c.claim_id, c) for c in draft.claims])
            for k, c in menu.items():
                if c.status == "withdrawn" and not any(o.subject == k for o in objections):
                    objections.append(ComparisonObjection(k, "commentary", "Find independent, scoped evidence.", k))
        self.budget.absorb(share)
        for o in objections:
            share.events.append(
                ComparisonEvent(
                    role="reviewer", action="objection", node="verify", detail=o.check, evidence_ids=[o.subject]
                )
            )
        return {"draft": draft, "verification": Verification(checked.checks, objections), "events": share.events}

    def route(self, state: ComparisonState) -> str:
        objections = state["verification"].objections
        if not self.options.request.feedback or state["corrected"] or any(o.check == "eligible" for o in objections):
            return "compose"
        return "correct" if objections else "compose"

    def correct(self, state: ComparisonState) -> ComparisonState:
        disputed = {}
        excluded = set()
        for o in state["verification"].objections:
            key = o.task_id or o.subject
            if key in state["commentary"]:
                result = state["commentary"][key]
                disputed[key] = replace(
                    result.task, scoped=True, exclude=frozenset(p.passage_id for p in result.passages)
                )
            else:
                excluded.add(o.subject)
        return {
            "corrected": True,
            "excluded": frozenset(excluded),
            "disputed": disputed,
            "events": [
                ComparisonEvent(
                    role="system", action="revision", node="correct", detail="Remove disputed inputs and retry once."
                )
            ],
        }

    def compose(self, state: ComparisonState) -> ComparisonState:
        draft = state["draft"]
        checked = state["verification"]
        if any(o.check == "eligible" for o in checked.objections) or any(
            c.check == "eligible" and c.status == "fail" for c in checked.checks
        ):
            logger.error("LEAKAGE")
            return {"draft": unavailable("Ineligible evidence rejected.")}
        if checked.objections or any(c.status == "fail" for c in checked.checks):
            if all(o.check == "commentary" for o in checked.objections) and all(
                c.check == "commentary" or c.status != "fail" for c in checked.checks
            ):
                rejected = {o.subject for o in checked.objections}
                kept = [c for c in draft.claims if c.claim_id not in rejected]
                draft = replace(
                    draft, claims=kept, passages={p: draft.passages[p] for c in kept for p in c.passage_ids}
                )
                checked = verify(draft, self.plan, self.store, self.options.concepts)
            if checked.objections or any(c.status == "fail" for c in checked.checks):
                draft = unavailable("Verification failed. The comparison has been withdrawn.")
        return {"draft": draft, "verification": checked}

    async def execute(self) -> ComparisonState:
        graph = StateGraph(ComparisonState)
        graph.add_node("dispatch", self.dispatch)
        graph.add_node("issuer", self.issuer, input_schema=Assignment)
        graph.add_node("compare", self.compare)
        graph.add_node("supervise", self.supervise)
        graph.add_node("commentary", self.commentary, input_schema=Assignment)
        graph.add_node("challenge", self.challenge)
        graph.add_node("verify", self.check)
        graph.add_node("correct", self.correct)
        graph.add_node("compose", self.compose)
        graph.add_edge(START, "dispatch")
        graph.add_conditional_edges("dispatch", lambda s: [Send("issuer", a) for a in s["pending"]] or "compare")
        graph.add_edge("issuer", "compare")
        graph.add_edge("compare", "supervise")
        graph.add_conditional_edges("supervise", lambda s: [Send("commentary", a) for a in s["pending"]] or "challenge")
        graph.add_edge("commentary", "challenge")
        graph.add_edge("challenge", "verify")
        graph.add_conditional_edges("verify", self.route)
        graph.add_edge("correct", "compare")
        graph.add_edge("compose", END)
        initial: ComparisonState = {
            "results": {},
            "commentary": {},
            "events": [],
            "corrected": False,
            "excluded": frozenset(),
        }
        return cast(ComparisonState, await graph.compile().ainvoke(initial, {"recursion_limit": 18}))
