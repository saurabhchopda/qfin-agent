"""Offline example questions. The answers are always recomputed."""

import json

from qfin_agent.comparison.contracts import ComparisonRequest
from qfin_agent.comparison.intent import resolve_as_of
from qfin_agent.financials.registry import ROOT


def scenarios() -> list[ComparisonRequest]:
    return [
        ComparisonRequest(question=r["question"], as_of=resolve_as_of(r["as_of"], r["question"]))
        for r in json.loads((ROOT / "examples.json").read_text())
    ]
