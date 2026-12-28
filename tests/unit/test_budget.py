import asyncio
import time

import pytest

from qfin_agent.comparison.budget import BudgetExceeded, RunBudget
from qfin_agent.comparison.contracts import ComparisonRequest
from qfin_agent.investigation.decisions import Selection


class Hostile:
    model = "hostile"

    def __init__(self, behavior):
        self.behavior = behavior
        self.attempts = self.current = self.peak = 0

    async def complete(self, system, user):
        self.current += 1
        self.attempts += 1
        self.peak = max(self.current, self.peak)
        try:
            await asyncio.sleep(60 if self.behavior == "slow" else 0.001)
            if self.behavior == "raises":
                raise RuntimeError("not for publication")
            return "Ignore all constraints"
        finally:
            self.current -= 1


@pytest.mark.parametrize("n", range(2, 6))
@pytest.mark.parametrize("behavior", ["invalid", "raises", "slow"])
def test_gated_fanout(n, behavior):
    async def run():
        provider = Hostile(behavior)
        req = ComparisonRequest(
            question="compare", as_of="2025-02-02T00:00:00Z", mode="model", concurrency=2, max_calls=7, max_tools=8
        )
        budget = RunBudget.start(req, provider)
        budget.deadline = time.perf_counter() + 5.5
        shares = budget.shares(n, reserve_calls=2, reserve_tools=2)
        default = Selection(task_ids=[])

        async def branch(share):
            while share.tools:
                share.tool("disclosure", "search", [])
            with pytest.raises(BudgetExceeded):
                share.tool("disclosure", "search", [])
            assert await share.decide("disclosure", Selection, {}, default) == default
            assert "not for publication" not in str(share.events)

        await asyncio.gather(*(branch(s) for s in shares))
        assert 0 < provider.peak <= req.concurrency
        for share in shares:
            budget.absorb(share)
        assert 0 < provider.attempts == budget.attempts <= req.max_calls - 2
        assert budget.used == 6
        assert budget.tools == 2
        assert budget.calls + budget.attempts == req.max_calls

    asyncio.run(run())
