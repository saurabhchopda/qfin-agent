"""D3. Corrupt one challenged D2 draft, then let the offline graph verify and revise it."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal, localcontext
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Any

from qfin_agent.comparison.budget import RunBudget
from qfin_agent.comparison.contracts import ComparisonRequest, Draft, FactCard, Verification
from qfin_agent.comparison.engine import fact_card
from qfin_agent.comparison.service import ComparisonService
from qfin_agent.comparison.workflow import ComparisonState, ComparisonWorkflow
from qfin_agent.evals.retrieval_v04 import proportion
from qfin_agent.financials.contracts import Cell, FactRow, Node, node_id
from qfin_agent.financials.metrics import NodeBuilder
from qfin_agent.financials.sections import Section, to_passages
from qfin_agent.financials.store import FinancialStore, IngestBatch

type Row = dict[str, Any]
SEED = 403
QUESTIONS = Path("evals/v04/dev/questions.jsonl")

# Fixed applicability strata. Randomize the operand within each question, never retry a miss.
QUOTES = {1: "GOOGL", 2: "MSFT", 37: "WMT", 38: "AMZN", 39: "NVDA"}
SAMPLE = {
    "wrong_tag": (1, 4, 11, 14, 32),
    "wrong_period": (2, 5, 8, 13, 40),
    "stale_derived_quarter": (3, 16, 21, 31, 35),
    "mismatched_vintages": (7, 17, 23, 31, 35),
    "sign": (12, 19, 20, 25, 30),
    "scale_1000": (1, 8, 9, 21, 24),
    "future_availability": (31, 32, 33, 34, 35),
    "swapped_ranking": (1, 4, 5, 7, 11),
    "bridge_row": (9, 25, 37, 38, 39),
    "headline_number": (2, 3, 8, 10, 15),
    "quote_scope": tuple(QUOTES),
    "quote_period": tuple(QUOTES),
}


@dataclass(frozen=True)
class Mutation:
    draft: Draft
    target: str
    before: str
    after: str


def _cell(d: Draft, cell: Cell, root: Node, graph: NodeBuilder, facts: dict[str, FactCard]) -> Mutation:
    def describe(draft: Draft, node: Node) -> str:
        # Include the actual accessions even if switching vintages did not change the dollars.
        summary = f"{node.node_id} {node.value}"
        if facts:
            leaves = [draft.nodes[k] for k in node.inputs] or [node]
            for leaf in leaves[-len(facts) :]:
                card = draft.facts[leaf.fact_id or ""]
                summary += (
                    f" | {card.accession} {card.tag} {card.start}/{card.end} available {card.available_at.date()}"
                )
        return summary

    changed = cell.model_copy(update={"value": root.value, "node_id": root.node_id})
    cells = [changed if c == cell else c for c in d.cells]
    result = replace(d, cells=cells, nodes=d.nodes | graph.nodes, facts=d.facts | facts)
    return Mutation(result, cell.cell_id, describe(d, d.nodes[cell.node_id or ""]), describe(result, root))


def _vintages(workflow: ComparisonWorkflow, d: Draft, cell: Cell, root: Node, *, stale: bool) -> list[FactRow]:
    """Use an earlier matched pair, or subtract a comparative published after the total."""
    if root.op != "subtract" or cell.metric_id not in {"revenue", "operating_cash_flow", "capital_expenditure"}:
        return []
    long, short = [d.facts[d.nodes[k].fact_id or ""] for k in root.inputs]
    spans = workflow.options.panels[cell.issuer_id].series[cell.metric_id].spans
    for version in reversed(spans[long.start, long.end]):
        total = version.row
        if version.conflict or total.available_at >= short.available_at:
            continue
        for part in reversed(spans[short.start, short.end]):
            if part.conflict:
                continue
            if (stale and part.row.available_at <= total.available_at) or (
                not stale and part.row.fact_id == short.fact_id
            ):
                return [total, part.row]
    return []


def _source(fault: str, workflow: ComparisonWorkflow, d: Draft, rng: Random) -> Mutation:
    # Change just one quarter's expression. Other cells can still use the original DAG.
    candidates: list[tuple[Cell, Node, list[FactRow]]] = []
    for issuer, panel in sorted(workflow.options.panels.items()):
        rows = panel.rows
        if fault == "future_availability":
            end = datetime.max.replace(tzinfo=UTC)
            rows = [
                r
                for r in workflow.store.panel_rows(panel.entity.cik, panel.concepts.tags(), end)
                if r.available_at > workflow.plan.as_of
            ]
        for cell in d.cells:
            if cell.issuer_id != issuer or cell.basis != "quarter" or not cell.node_id:
                continue
            root = d.nodes[cell.node_id]
            if fault in {"stale_derived_quarter", "mismatched_vintages"}:
                pair = _vintages(workflow, d, cell, root, stale=fault == "stale_derived_quarter")
                if pair:
                    candidates.append((cell, root, pair))
                continue
            if root.op not in {"divide", "fact"}:
                continue
            leaf = d.nodes[root.inputs[-1]] if root.inputs else root
            if not leaf.fact_id or not leaf.start:
                continue
            source = d.facts[leaf.fact_id]
            for row in rows:
                if row.unit != "USD" or not row.start or row.value <= 0:
                    continue
                same_span = (row.start, row.end) == (source.start, source.end)
                if fault == "wrong_tag":
                    use = (
                        same_span
                        and row.accession == source.accession
                        and row.tag != source.tag
                        and row.value != source.value
                    )
                elif fault == "wrong_period":
                    use = (
                        row.tag == source.tag
                        and row.end != source.end
                        and row.value != source.value
                        and 77 <= (row.end - row.start).days + 1 <= 120
                    )
                else:
                    use = same_span and row.tag == source.tag and row.value == source.value
                if use:
                    candidates.append((cell, root, [row]))
    # Prefer restatements. A superseded pair can also yield the same dollar amount.
    restated = [c for c in candidates if len(c[2]) == 2 and c[2][0].value - c[2][1].value != c[0].value]
    cell, root, replacements = rng.choice(restated or candidates)
    panel = workflow.options.panels[cell.issuer_id]
    refs = {f.accession: f for f in workflow.store.filings(panel.entity.cik, datetime.max.replace(tzinfo=UTC))}
    facts = {r.fact_id: fact_card(cell.issuer_id, r, refs[r.accession], panel.concepts) for r in replacements}
    graph = NodeBuilder()
    inputs = [graph.fact(r) for r in replacements]
    if root.op == "divide":
        numerator = root.inputs[0]
        graph.nodes[numerator] = d.nodes[numerator]
        inputs.insert(0, numerator)
    key = (
        inputs[0] if root.op == "fact" else graph.combine(root.op, inputs, root.label, root.unit, root.start, root.end)
    )
    return _cell(d, cell, graph.nodes[key], graph, facts)


def _add_quotes(store: FinancialStore) -> None:
    """Synthetic passages only in the scratch DB. Amounts are quarterly YoY cost deltas in millions."""
    fixtures = {
        "GOOGL": ("0001652044-26-000084", 10050),
        "MSFT": ("0001193125-26-436133", 5677),
        "WMT": ("0000104169-26-000174", 6297),
        "AMZN": ("0001018724-26-000040", 5903),
        "NVDA": ("0001045810-26-000101", 14011),
    }
    ciks = {e.issuer_id: e.cik for e in store.entities()}
    for issuer, (accession, amount) in fixtures.items():
        cik = ciks[issuer]
        ref = next(f for f in store.filings(cik, datetime.max.replace(tzinfo=UTC)) if f.accession == accession)
        text = f"Cost of revenue increased by ${amount:,} million for the quarter ended {ref.period_end}."
        prior = "2025-10-26" if issuer == "NVDA" else str(ref.period_end.replace(year=ref.period_end.year - 1))
        sections = [
            Section(["Consolidated results"], [text]),
            Section(["Domestic segment"], [text]),
            Section(["Consolidated results"], [text.replace(str(ref.period_end), prior)]),
        ]
        store.ingest(IngestBatch(kind="disclosures", cik=cik, passages=to_passages(sections, accession)))


def _quote(fault: str, d: Draft, workflow: ComparisonWorkflow, issuer: str) -> Mutation:
    claim = next(c for c in d.claims if c.claim_id == f"{issuer}.cost_of_revenue" and c.status == "supported")
    old = d.passages[claim.passage_ids[0]]
    clean, segment, past = [p for p in workflow.passages[issuer] if p.accession == old.accession]
    if old.passage_id != clean.passage_id:
        raise ValueError("Expected the consolidated current-period quote as the control")
    source = segment if fault == "quote_scope" else past
    card = old.model_copy(update={"passage_id": source.passage_id, "headings": source.headings, "text": source.text})
    changed = claim.model_copy(update={"text": card.text, "passage_ids": [card.passage_id]})
    cards = dict(d.passages)
    del cards[old.passage_id]
    cards[card.passage_id] = card
    result = replace(d, claims=[changed if c == claim else c for c in d.claims], passages=cards)
    return Mutation(result, claim.claim_id, old.passage_id, card.passage_id)


def inject(fault: str, draft: Draft, rng: Random, workflow: ComparisonWorkflow, issuer: str = "") -> Mutation:
    if fault in {"quote_scope", "quote_period"}:
        return _quote(fault, draft, workflow, issuer)
    if fault == "swapped_ranking":
        table = next(r for r in draft.rankings if r.primary)
        a, b, *others = table.rows
        if a.position != 1 or b.position != 2:
            raise ValueError("Need two different ranks")
        rows = [b.model_copy(update={"position": 1}), a.model_copy(update={"position": 2}), *others]
        from qfin_agent.comparison.entities import display_name

        swapped = table.model_copy(update={"rows": rows, "leader": b.issuer_id})
        conclusion = draft.conclusion.model_copy(
            update={
                "leader": b.issuer_id,
                "headline": draft.conclusion.headline.replace(
                    f"{display_name(a.issuer_id)} leads", f"{display_name(b.issuer_id)} leads"
                ),
            }
        )
        result = replace(draft, rankings=[swapped if t == table else t for t in draft.rankings], conclusion=conclusion)
        return Mutation(result, "ranking", a.issuer_id, b.issuer_id)
    if fault == "headline_number":
        original = draft.conclusion.headline
        match = rng.choice(list(re.finditer(r"\d[\d,]*\.\d+(?= bps|%)", original)))
        changed = str(Decimal(match[0].replace(",", "")) + 1)
        text = original[: match.start()] + changed + original[match.end() :]
        result = replace(draft, conclusion=draft.conclusion.model_copy(update={"headline": text}))
        return Mutation(result, "headline", match[0], changed)
    if fault == "bridge_row":
        bridge = rng.choice([b for b in draft.bridges if b.rows and b.total_node_id])
        row = rng.choice(bridge.rows)
        with localcontext(prec=40):
            value = row.contribution_bps + 10
        contributions = [r.model_copy(update={"contribution_bps": value}) if r == row else r for r in bridge.rows]
        bridges = [b.model_copy(update={"rows": contributions}) if b == bridge else b for b in draft.bridges]
        return Mutation(
            replace(draft, bridges=bridges), bridge.total_node_id or "", str(row.contribution_bps), str(value)
        )
    if fault in {"sign", "scale_1000"}:
        basis = "quarter" if fault == "scale_1000" else "yoy"
        cell = rng.choice(
            [
                c
                for c in draft.cells
                if c.basis == basis
                and c.value
                and c.node_id
                and (basis == "yoy" or (c.unit == "USD" and draft.nodes[c.node_id].op == "subtract"))
            ]
        )
        root = draft.nodes[cell.node_id or ""]
        with localcontext(prec=40):
            value = root.value * (-1 if fault == "sign" else 1000)
        key = node_id(root.op, root.inputs, value, root.unit, root.start, root.end)
        graph = NodeBuilder()
        graph.nodes[key] = root.model_copy(update={"node_id": key, "value": value})
        return _cell(draft, cell, graph.nodes[key], graph, {})
    if fault not in SAMPLE:
        raise ValueError(f"Unknown D3 fault {fault}")
    return _source(fault, workflow, draft, rng)


class _Trial(ComparisonWorkflow):
    """Observe the first verdict even when compose or a second check replaces it."""

    fault = ""
    quote_issuer = ""
    seed = str(SEED)
    mutation: Mutation | None = None
    original: Draft
    first: Verification

    async def check(self, state: ComparisonState) -> ComparisonState:
        if not state["corrected"]:
            self.original = state["draft"]
            if self.fault:
                rng = Random(self.seed)  # noqa: S311 - repeatable experiment
                self.mutation = inject(self.fault, self.original, rng, self, self.quote_issuer)
                if self.mutation.draft == self.original or self.mutation.before == self.mutation.after:
                    raise ValueError("D3 injection had no effect")
                state = {**state, "draft": self.mutation.draft}
        result = await super().check(state)
        if not state["corrected"]:
            self.first = result["verification"]
        return result


def _outputs(d: Draft) -> dict[str, object]:
    return {
        "ranking": (d.rankings, d.conclusion.leader),
        "headline": d.conclusion.headline,
        "conclusion": (d.conclusion.kind, d.conclusion.strength, d.conclusion.detail),
        "qualifications": [(c.test, c.severity, c.finding) for c in d.challenges if c.severity != "informs"],
        **{c.cell_id: c for c in d.cells},
        **{b.total_node_id or b.subject: b for b in d.bridges},
        **{c.claim_id: (c, [d.passages[k] for k in c.passage_ids]) for c in d.claims if c.status != "withdrawn"},
    }


def _outcome(trial: _Trial, state: ComparisonState, control: _Trial) -> Row:
    """Only exact restoration earns a repair. Report other changed outputs as collateral harm."""
    mutation = trial.mutation
    if mutation is None or trial.original != control.original:
        raise ValueError("Missing injection or unmatched D3 control")
    target = mutation.target
    subject = "LEAKAGE" if trial.fault == "future_availability" else target
    alarms = {(o.check, o.subject) for o in control.first.objections}
    detected = any(o.subject == subject and (o.check, o.subject) not in alarms for o in trial.first.objections)
    final = state["draft"]
    corrected = state["corrected"]
    clean, published = _outputs(trial.original), _outputs(final)
    affected = {target, "headline"} if target == "ranking" else {target}
    collateral = sorted(
        k for k in clean.keys() | published.keys() if k not in affected and clean.get(k) != published.get(k)
    )
    withdrawn = not final.cells or target not in published
    return {
        "seed": trial.seed,
        "target": target,
        "before": mutation.before,
        "after": mutation.after,
        "detected": detected,
        "objections": [f"{o.check} - {o.requirement}" for o in trial.first.objections],
        "feedback": corrected,
        "repair": detected and corrected and final == trial.original,
        "withdrawal": withdrawn,
        "harm": corrected and bool(collateral),
        "collateral": collateral if corrected else [],
        "abstained": not final.cells,
    }


async def _case(service: ComparisonService, question: Row, *, quotes: bool) -> tuple[Row, list[Row]]:
    key = question["id"]
    number = int(key.removeprefix("d2-"))
    req = ComparisonRequest.model_validate(
        {"question": question["question"], "as_of": question["as_of"], "feedback": True}
    )
    clean: Row = {"id": key, "synthetic_quotes": quotes}
    runs: list[Row] = [
        {"id": key, "cluster": question["cluster"], "fault": f, "seed": f"{SEED}/{f}/{key}"}
        for f, ids in SAMPLE.items()
        if number in ids and f.startswith("quote_") == quotes
    ]
    try:
        plan, options = service.prepare(req, service.store.watermark())
        clean["intent"] = plan.intent.status
        if plan.intent.status != "ok":
            for row in runs:
                row.update(detected=False, crash="MissingDraft")
            return clean, runs
        control = _Trial(plan, service.store, RunBudget.start(req, None), options)
        state = await control.execute()
        clean["alarms"] = [o.check for o in control.first.objections]
        clean["feedback"] = state["corrected"]
    except Exception as exc:
        clean["crash"] = type(exc).__name__
        for row in runs:
            row.update(detected=False, crash="ControlFailed")
        return clean, runs
    for row in runs:
        trial = _Trial(plan, service.store, RunBudget.start(req, None), options)
        trial.fault, trial.quote_issuer = row["fault"], QUOTES.get(number, "")
        trial.seed = row["seed"]
        try:
            result = await trial.execute()
        except Exception as exc:
            row.update(detected=False, crash=type(exc).__name__)
        else:
            row.update(_outcome(trial, result, control))
    return clean, runs


def _summary(clean: list[Row], runs: list[Row]) -> Row:
    def counts(rows: list[Row]) -> Row:
        clusters = {r["cluster"] for r in rows}
        hits = sum(all(r["detected"] for r in rows if r["cluster"] == key) for key in clusters)
        return {
            "cluster_detection": proportion(hits, len(clusters)),
            "injections": len(rows),
            **{
                k: sum(bool(r.get(k)) for r in rows)
                for k in ("detected", "feedback", "repair", "harm", "withdrawal", "abstained", "crash")
            },
        }

    controls = [r for r in clean if "alarms" in r and not r["synthetic_quotes"]]
    quotes = [r for r in clean if "alarms" in r and r["synthetic_quotes"]]
    return {
        "version": "d3-1",
        "seed": SEED,
        "clean_d2_false_alarms": proportion(sum(bool(r["alarms"]) for r in controls), len(controls))
        if controls
        else None,
        "clean_quote_false_alarms": proportion(sum(bool(r["alarms"]) for r in quotes), len(quotes)) if quotes else None,
        "unverified_intents": [r["id"] for r in clean if "alarms" not in r and "crash" not in r],
        "control_crashes": sum("crash" in r for r in clean),
        "by_class": {f: counts([r for r in runs if r["fault"] == f]) for f in SAMPLE},
        "overall": counts(runs),
        "controls": clean,
        "runs": runs,
    }


async def _run(service: ComparisonService) -> Row:
    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()]
    if {q["id"] for q in questions} != {f"d2-{n:03}" for n in range(1, 49)} or len(questions) != 48:
        raise ValueError("Expected 48 distinct D2 questions")
    clean, runs = [], []
    for quotes in (False, True):
        if quotes:
            _add_quotes(service.store)
        for q in questions:
            if quotes and int(q["id"][3:]) not in QUOTES:
                continue
            control, cases = await _case(service, q, quotes=quotes)
            clean.append(control)
            runs.extend(cases)
    return _summary(clean, runs)


def evaluate(output: Path, *, check: bool = False) -> bool:
    with TemporaryDirectory() as tmp:
        service = ComparisonService(Path(tmp))
        try:
            report = asyncio.run(_run(service))
        finally:
            service.store.close()
    data = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    path = output / "faults.json"
    if check:
        return path.is_file() and path.read_bytes() == data
    output.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True
