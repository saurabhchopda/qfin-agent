"""Offline demonstration of the analyst workflow. Uses bundled inputs and the real service path."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from qfin_agent.policy import PolicyConfig, PortfolioSnapshot, Position
from qfin_agent.report import ViewEntry, to_html
from qfin_agent.runs import AnalysisRequest, RunRecord, RunStore
from qfin_agent.service import AnalystService, counterfactual
from qfin_agent.workspace import open_service

APPLE = "Apple, fiscal Q3 2023"
REPLAY = "Larkfield (fictional), 30 July 2025"
EXPOSURE = "Exposure check (fictional)"
VOLATILITY = "Volatility forecast (fictional prices)"
FAILURE = "When something fails"

INVESTIGATION = (
    "Apple's quarterly operating income fell. Did its operating margin also decline? "
    "Check the nine-month figure, explain the difference, and challenge the claim that lower R&D spending "
    "caused the quarterly result."
)
APPLE_AS_OF = "2023-08-04T10:00:00-04:00"
LARKFIELD = "Did Larkfield's operating margin improve in Q2 2025?"
REPLAY_TIMES = ("16:00", "16:06", "16:07", "16:08", "16:21", "16:22")
PORTFOLIO = PortfolioSnapshot(
    cash_weight=0.35,
    positions=[Position(ticker="LARKFIELD", weight=0.05), Position(ticker="OTHER HOLDINGS", weight=0.60)],
    current_drawdown=0.0,
    max_drawdown=0.06,
)


class SimulatedOutage:
    """A provider that always fails, used to show how a failure looks."""

    model = "simulated-outage"

    async def complete(self, system: str, user: str) -> str:  # noqa: ARG002
        raise ConnectionError


def replay_time(clock: str) -> str:
    return f"2025-07-30T{clock}:00-04:00"


class Demo:
    def __init__(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.runs = RunStore(folder / "runs")
        self.service = open_service(folder)
        self.entries: list[ViewEntry] = []
        self.records: list[RunRecord] = []

    def ask(self, group: str, label: str, *, service: AnalystService | None = None, **fields: Any) -> RunRecord:
        request = AnalysisRequest.model_validate(fields)
        record, timing = asyncio.run((service or self.service).analyze(request))
        self.runs.save(record, timing)
        return self.keep(group, label, record)

    def keep(self, group: str, label: str, record: RunRecord) -> RunRecord:
        self.entries.append(ViewEntry(group=group, label=label, run_id=record.run_id))
        self.records.append(record)
        return record

    def run(self) -> str:
        """Run every case, write the artifacts and return a plain-text summary."""
        quarter = self.ask(
            APPLE, "Quarter", question="Did Apple's operating margin improve in the quarter?", as_of=APPLE_AS_OF
        )
        nine = self.ask(
            APPLE,
            "Nine months",
            question="Did Apple's operating margin improve over the nine months?",
            as_of=APPLE_AS_OF,
        )
        self.ask(APPLE, "No period given", question="Did Apple's operating margin improve?", as_of=APPLE_AS_OF)

        lines = [
            "Case A  Apple 10-Q, fiscal Q3 2023",
            f"  quarter      {_result(quarter)}",
            f"  nine months  {_result(nine)}",
            "Case B  Fictional report and correction, New York time",
        ]
        replays = {}
        for clock in REPLAY_TIMES:
            replays[clock] = self.ask(REPLAY, clock, question=LARKFIELD, as_of=replay_time(clock))
            lines.append(f"  {clock}        {_result(replays[clock])}")
        again, _ = asyncio.run(self.service.analyze(AnalysisRequest(question=LARKFIELD, as_of=replay_time("16:08"))))
        same = again == replays["16:08"]
        lines.append(f"  16:08 again  {'identical record recovered' if same else 'MISMATCH'} ({again.run_id})")

        exposure: dict[str, Any] = {
            "question": LARKFIELD,
            "as_of": replay_time("16:08"),
            "portfolio": PORTFOLIO,
            "portfolio_as_of": replay_time("16:00"),
            "proposed_weight": 0.20,
        }
        base = self.ask(EXPOSURE, "Raise to 20%", **exposure)
        child = counterfactual(base, PolicyConfig(max_position_weight=0.25))
        self.runs.save(child)
        self.records.append(child)
        lines += [
            "Case C  5% held, 20% proposed",
            f"  15% cap      {_policy(base)}",
            f"  25% cap      {_policy(child)} (child of {base.run_id})",
        ]

        before, after = replays["16:06"].forecast, replays["16:22"].forecast
        lines += [
            "Volatility  Next five sessions, fictional prices",
            f"  30 July      {_volatility(replays['16:08'])}",
            f"               {'unchanged' if before == after else 'MOVED'} by the filing and its correction",
        ]
        for label, day in (("31 July, model rolled back", "2025-07-31"), ("8 August, stale prices", "2025-08-08")):
            run = self.ask(VOLATILITY, label, question=LARKFIELD, as_of=f"{day}T10:00:00-04:00")
            lines.append(f"  {label.split(',')[0]:<13}{_volatility(run)}")

        outage = open_service(self.folder, SimulatedOutage())
        failed = self.ask(
            FAILURE,
            "Model outage (simulated)",
            service=outage,
            question=LARKFIELD,
            as_of=replay_time("16:08"),
            commentary="model",
        )
        if failed.commentary:
            lines.append(f"Provider outage  {failed.commentary.status}, facts unchanged")

        page = self.folder / "index.html"
        page.write_text(to_html(self.entries, self.records), "utf-8")
        lines.append(f"\nOpen {page}")
        return "\n".join(lines)


def _result(run: RunRecord) -> str:
    if run.comparison is None:
        return f"{run.answer.status}: {run.answer.detail}"
    c = run.comparison
    return f"{c.direction} {c.change_bps:+.2f} bps ({c.prior_ratio:.2%} to {c.current_ratio:.2%})"


def _volatility(run: RunRecord) -> str:
    f = run.forecast
    if f.annualized_volatility_pct is None:
        return f"unavailable: {f.reason}"
    account = ", ".join(f"{i.annualized_volatility_pct:.1f}% at {i.stock_weight:.0%} in stock" for i in f.illustration)
    return f"{f.annualized_volatility_pct:.1f}% annualized, {f.model_version} ({account})"


def _policy(run: RunRecord) -> str:
    if run.policy is None:
        return "not evaluated"
    rules = ", ".join(run.policy.triggered_rules)
    return f"{run.policy.decision}{f' by {rules}' if rules else ''}, no order placed"
