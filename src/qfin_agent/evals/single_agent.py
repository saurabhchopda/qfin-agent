"""S3. One sequential menu with a single decision maker and mandatory numeric checks."""

from dataclasses import replace
from typing import Literal

from qfin_agent.comparison.budget import Share
from qfin_agent.comparison.challenge import challenge
from qfin_agent.comparison.commentary import research_line
from qfin_agent.comparison.contracts import CommentaryResult, Role
from qfin_agent.comparison.verify import verify
from qfin_agent.comparison.workflow import ComparisonState, ComparisonWorkflow
from qfin_agent.investigation.contracts import Record


class Step(Record):
    action: Literal["research", "emphasize", "withdraw", "finish"]
    target: str | None = None


class _Agent(Share):
    """Keep the same role and context for the nested passage menu, too."""

    context: dict[str, object]

    async def decide[T: Record](self, role: Role, schema: type[T], payload: dict[str, object], default: T) -> T:
        del role
        return await super().decide("supervisor", schema, self.context | payload, default)


async def single_agent(workflow: ComparisonWorkflow, state: ComparisonState) -> ComparisonState:
    """Use the same panels, line search, citation, challenge and verification tools as the graph.

    Caller supplies the computed comparison. One shared allowance covers the loop and retries.
    The agent can emphasize a challenge or discard a citation but cannot override a failed check.
    """
    budget = workflow.budget
    if budget.provider is None:
        raise ValueError("S3 requires an explicit model provider.")
    plan = workflow.plan
    draft = challenge(plan, state["draft"], state["results"])
    tasks = {t.task_id: t for t in workflow.menu(state)}
    tests: set[str] = {c.test for c in draft.challenges}
    results: dict[str, CommentaryResult] = {}
    selected: list[str] = []
    agent = _Agent(budget, budget.calls, budget.tools - 1)
    budget.calls = 0
    budget.tools = 1  # always reserve verification
    while agent.calls:
        agent.node, agent.issuer_id = "single", None
        agent.context = {
            "goal": plan.intent.goal,
            "metrics": plan.metrics,
            "leader": draft.conclusion.leader,
            "review": [
                {"id": key, "quote": r.claim.text, "status": r.claim.status, "source": [p.text for p in r.passages]}
                for key, r in results.items()
                if r.claim
            ],
            "emphasized": selected,
        }
        menu: dict[str, list[str]] = {
            "research": sorted(tasks) if agent.tools >= 2 else [],
            "withdraw": [key for key, result in results.items() if result.claim],
            "emphasize": sorted(tests),
        }
        if not any(menu.values()):
            break
        step = await agent.decide(
            "supervisor",
            Step,
            {"menu": menu, "task": "Choose one listed target or finish. Withdraw unsupported explanations."},
            Step(action="finish"),
        )
        if step.action == "finish":
            break
        key = step.target
        if not key or key not in menu[step.action]:
            agent.fallback("supervisor", "Unknown target.")
            break
        if step.action == "research":
            task = tasks.pop(key)
            results[key] = await research_line(
                task, agent, workflow.options.panels[task.issuer_id], workflow.passages[task.issuer_id]
            )
        elif step.action == "withdraw":
            del results[key]
        else:
            tests.remove(key)
            selected.append(key)
    budget.absorb(agent)
    draft = replace(
        draft,
        claims=[r.claim for r in results.values() if r.claim and r.claim.status != "withdrawn"],
        passages={
            p.passage_id: p for r in results.values() if r.claim and r.claim.status != "withdrawn" for p in r.passages
        },
        challenges=sorted(draft.challenges, key=lambda c: c.test not in selected),
    )
    check = budget.shares(1, cap=0)[0]
    check.node = "verify"
    check.tool("system", "Verify the final comparison.", [])
    budget.absorb(check)
    checked = verify(draft, plan, workflow.store, workflow.options.concepts)
    state["events"].extend([*agent.events, *check.events])
    state.update(workflow.compose({"draft": draft, "verification": checked}))
    return state
