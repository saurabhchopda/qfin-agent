"""Slices that run the production service: exact arithmetic and awkward evidence. Neither uses retrieval scores."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from qfin_agent.evals import FROZEN_VERSION
from qfin_agent.evidence import EvidenceStore
from qfin_agent.evidence.bundle import build_document
from qfin_agent.evidence.models import Issuer
from qfin_agent.policy import PortfolioSnapshot, Position
from qfin_agent.runs import AnalysisRequest, RunRecord
from qfin_agent.sec import Fetched, parse_filing
from qfin_agent.service import AnalystService, _run_id

TOLERANCE_BPS = Decimal("0.01")


def _run(service: AnalystService, **fields: Any) -> RunRecord:
    record, _ = asyncio.run(service.analyze(AnalysisRequest(**fields)))
    return record


def structured_cases(folder: Path, split: str, labels: dict) -> list[dict]:
    """Ask margin questions over real SEC facts, parsed by the same code as a live refresh."""
    data = json.loads((folder / "structured.json").read_text("utf-8"))
    store = EvidenceStore()
    for f in data["filings"]:
        issuer = Issuer(issuer_id=f["issuer"], ticker=f["issuer"], name=f["name"], aliases=f["aliases"], cik=f["cik"])
        store.add_issuer(issuer)
        facts, recent = {"facts": {"us-gaap": _as_units(f["facts"])}}, {k: [v] for k, v in f["row"].items()}
        document = parse_filing(
            f["issuer"],
            f["accession"],
            _fetched(f, facts),
            _fetched(f, {"filings": {"recent": recent}}),
        )
        store.add_document(document)
    service, out = AnalystService(store), []
    for case in data["cases"]:
        if case["split"] != split:
            continue
        run, key = _run(service, question=case["question"], as_of=case["as_of"]), labels[case["id"]]
        observed = run.comparison
        operands = [int(o.value * o.scale) for o in observed.operands] if observed else []
        failure: str | None
        if observed is None:
            failure = "routing"
        elif sorted(operands) != sorted(key["operands"]):
            failure = "extraction"
        elif abs(observed.change_bps - Decimal(key["change_bps"])) > TOLERANCE_BPS:
            failure = "arithmetic"
        else:
            failure = None if run.answer.code == key["direction"] else "generation"
        out.append(
            _row(case, run, failure)
            | {
                "issuer": case["issuer"],
                "expected": {"change_bps": key["change_bps"], "direction": key["direction"]},
                "observed": {"change_bps": f"{observed.change_bps:.6f}" if observed else None, "code": run.answer.code},
            }
        )
    return out


def robustness_cases(folder: Path, split: str, labels: dict) -> list[dict]:
    """Check revisions, duplicates, conflicts, stale data and instructions hidden in a document."""
    data = json.loads((folder / "robustness.json").read_text("utf-8"))
    store = EvidenceStore()
    for item in data["issuers"]:
        store.add_issuer(Issuer(**item))
    for item in [*data["documents"], *(d for d in data["documents"] if d["doc_id"] in data["resend"])]:
        store.add_document(build_document(item, item["statement"]))
    service, out = AnalystService(store), []
    issuers = {i["name"]: i["issuer_id"] for i in data["issuers"]}
    for case in data["cases"]:
        if case["split"] != split:
            continue
        issuer = next(v for k, v in issuers.items() if k in case["question"])
        run = _run(
            service,
            question=case["question"],
            as_of=case["as_of"],
            portfolio=_portfolio(issuer, data["portfolio"]),
            portfolio_as_of=case["as_of"],
            proposed_weight=data["proposed_weight"],
        )
        expected = labels[case["id"]]
        observed = {
            "status": run.answer.status.value,
            "change_bps": f"{run.comparison.change_bps.normalize():f}" if run.comparison else None,
            "flags": run.review_flags,
            "decision": run.policy.decision.value if run.policy else None,
        }
        failure = None if observed == expected else "behavior"
        out.append(_row(case, run, failure) | {"kind": case["kind"], "expected": expected, "observed": observed})
    return out


def _row(case: dict, run: RunRecord, failure: str | None) -> dict:
    documents = sorted({d.doc_id for d in run.evidence})
    # Preserve the recorded experiment's ID namespace. Observations above still use today's calculator.
    versions = run.versions.model_copy(update={"code": FROZEN_VERSION})
    recorded_id = _run_id(None, run.request, versions, run.forecast, None)
    base = {"id": case["id"], "question": case["question"], "as_of": case["as_of"], "run_id": recorded_id}
    return base | {"evidence": documents, "correct": failure is None, "failure": failure}


def _as_units(facts: dict[str, list]) -> dict:
    return {tag: {"units": {"USD": rows}} for tag, rows in facts.items()}


def _fetched(filing: dict, body: dict) -> Fetched:
    return Fetched(
        url=filing["url"],
        sha256=filing["sha256"],
        retrieved_at=datetime.fromisoformat(filing["retrieved_at"]),
        from_cache=True,
        body=json.dumps(body),
    )


def _portfolio(issuer: str, weights: dict[str, float]) -> PortfolioSnapshot:
    return PortfolioSnapshot(
        cash_weight=weights["cash_weight"],
        positions=[
            Position(ticker=issuer, weight=weights["issuer_weight"]),
            Position(ticker="OTHER", weight=weights["other_weight"]),
        ],
        current_drawdown=0.0,
        max_drawdown=0.0,
    )
