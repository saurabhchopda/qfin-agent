"""Offline H-2. The caller verifies both seals before invoking evaluate."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from time import perf_counter

from qfin_agent.comparison.commentary import _safe, reconcile, search
from qfin_agent.evals.comparison import FROZEN_VERSION, Row, _rows
from qfin_agent.evals.experiment import mcnemar
from qfin_agent.evals.retrieval_v04 import SYSTEMS, latency, proportion, score, summarize
from qfin_agent.evidence.models import UtcDatetime
from qfin_agent.financials.contracts import FilingRef, PassageRow, Record
from qfin_agent.financials.edgar import PERIODIC
from qfin_agent.financials.panel import FinancialPanel
from qfin_agent.financials.registry import load_concepts, load_glossary
from qfin_agent.financials.store import FinancialStore
from qfin_agent.rag.retriever import BM25
from qfin_agent.runs import canonical

DATA = Path("evals/v04/heldout")
LINES = load_glossary().lines


class Question(Record):
    id: str
    question: str
    issuer: str
    line: str
    accession: str
    as_of: UtcDatetime
    cluster: str | None = None
    category: str | None = None


def _rank(q: Question, system: str, pool: list[PassageRow], times: Row) -> list[str]:
    # Preserve the full positive-match list for MRR. Production diversifies to one hit per filing.
    start = perf_counter()
    index = BM25([" ".join([*p.headings, p.text]) if system == "R3" else p.text for p in pool])
    indexed = perf_counter()
    terms = " ".join(LINES[q.line]) + " increased decreased driven by primarily due to"
    query = {"R0": q.question, "R1": q.question, "R2": f"{q.question} {terms}", "R3": terms}[system]
    scores = index.scores(query)
    ranking = [
        pool[i].passage_id
        for i in sorted(range(len(pool)), key=lambda i: (-scores[i], pool[i].passage_id))
        if scores[i] > 0
    ]
    times["index_ms"].append(1000 * (indexed - start))
    times["search_ms"].append(1000 * (perf_counter() - indexed))
    return ranking


def _commentary(q: Question, panel: FinancialPanel, ref: FilingRef, target: list[PassageRow]) -> Row:
    attempts = []
    exclude: set[str] = set()
    for scoped in (False, True):
        hits = search(target, q.line, [ref], scoped=scoped, exclude=exclude)
        if not hits:
            break
        p = hits[0].passage
        result = reconcile(p, q.line, panel)
        attempts.append({"passage_id": p.passage_id, **asdict(result)})
        if result.status != "conflicts":
            return {"status": result.status, "attempts": attempts}
        if not result.sentence:
            break
        exclude.add(p.passage_id)
    return {"status": "withdrawn" if exclude else "no_claim", "attempts": attempts}


def _run(workspace: Path, questions: list[Question]) -> tuple[list[Row], dict[str, PassageRow], Row]:
    concepts = load_concepts(workspace / "concepts.local.json")
    times: Row = {s: {"index_ms": [], "search_ms": []} for s in SYSTEMS}
    passages: dict[str, PassageRow] = {}
    rows: list[Row] = []
    with closing(FinancialStore(workspace / "evidence.sqlite")) as store:
        watermark = store.watermark()
        entities = {e.issuer_id: e for e in store.entities(watermark=watermark)}
        for i, q in enumerate(questions):
            panel = FinancialPanel.load(store, entities[q.issuer], q.as_of, concepts, watermark)
            refs = {f.accession: f for f in panel.filings if f.form in PERIODIC}
            if q.accession not in refs:
                raise ValueError(f"Ineligible filing for {q.id}")
            ref = refs[q.accession]
            pool = store.passages(panel.entity.cik, list(refs), q.as_of, watermark)
            target = [p for p in pool if p.accession == q.accession]
            by_id = {p.passage_id: p for p in target}
            passages.update(by_id)
            eligible = [p for p in pool if _safe(p)]
            scoped = [p for p in eligible if p.accession == q.accession]
            row: Row = q.model_dump(mode="json") | {
                "cluster": q.cluster or q.id,
                "category": q.category or q.line,
                "period_end": ref.period_end.isoformat(),
                "form": ref.form,
                "errors": {},
                "top1_reconciled": {},
            }
            offset = i % len(SYSTEMS)
            for s in SYSTEMS[offset:] + SYSTEMS[:offset]:
                row["top1_reconciled"][s] = False
                try:
                    ranking = _rank(q, s, eligible if s == "R0" else scoped, times[s])
                    row[s] = ranking
                    if ranking and ranking[0] in by_id:
                        check = reconcile(by_id[ranking[0]], q.line, panel)
                        row["top1_reconciled"][s] = check.status == "reconciled"
                except Exception as exc:
                    row[s] = []
                    row["errors"][s] = type(exc).__name__
            try:
                row["commentary"] = _commentary(q, panel, ref, target)
            except Exception as exc:
                row["commentary"] = {"status": "error", "attempts": []}
                row["errors"]["commentary"] = type(exc).__name__
            rows.append(row)
    return rows, passages, times


def _score(row: Row, label: Row, passages: dict[str, PassageRow]) -> None:
    if label["provenance"]["origin"] != "model_from_filing" or not label["points"]:
        raise ValueError(f"Missing provenance or evidence for {row['id']}")
    groups = []
    for point in label["points"]:
        ids = point["passages"]
        quote = point["quote"]
        if not (isinstance(ids, list) and ids and quote.strip() and point["accession"] == row["accession"]) or any(
            pid not in passages or passages[pid].accession != row["accession"] or quote not in passages[pid].text
            for pid in ids
        ):
            raise ValueError(f"Invalid evidence for {row['id']}")
        groups.append(set(ids))
    row["evidence"] = [sorted(group) for group in groups]
    for s in SYSTEMS:
        row[s] = score(row[s], groups)
    result = row["commentary"]
    result["reconciled_on_key"] = result["status"] == "reconciled" and any(
        result["attempts"][-1]["passage_id"] in group for group in groups
    )


def _summary(rows: list[Row]) -> Row:
    # Reuse D4's retrieval measures, replacing its unclustered paired tests for variant prompts.
    systems = summarize(rows)["systems"]
    outcomes: dict[str, dict[str, bool]] = {}
    for s in SYSTEMS:
        clusters: dict[str, bool] = {}
        for r in rows:
            key = r["cluster"]
            clusters[key] = clusters.get(key, True) and r[s]["all_at_5"]
        outcomes[s] = clusters
        systems[s]["reconciled_quote_rate"] = proportion(sum(r["top1_reconciled"][s] for r in rows), len(rows))
        systems[s]["cluster_all_at_5"] = proportion(sum(clusters.values()), len(clusters))
    pairs = {}
    for before, after in pairwise(SYSTEMS):
        a, b = outcomes[before], outcomes[after]
        pairs[f"{after}_vs_{before}"] = {
            "wins": [k for k in a if b[k] and not a[k]],
            "losses": [k for k in a if a[k] and not b[k]],
            **mcnemar(list(a.values()), list(b.values())),
        }
    claims = [r["commentary"] for r in rows]
    disputed = [
        c
        for c in claims
        if c["attempts"] and c["attempts"][0]["status"] == "conflicts" and c["attempts"][0]["sentence"]
    ]
    statuses = ("reconciled", "directional", "withdrawn", "no_claim", "error")
    return {
        "questions": len(rows),
        "clusters": len(outcomes["R0"]),
        "systems": systems,
        "paired_all_required_at_5": pairs,
        "commentary": {s: proportion(sum(c["status"] == s for c in claims), len(rows)) for s in statuses},
        "withdrawn_without_retry": proportion(len(disputed), len(rows)),
        "reconciled_on_key": proportion(sum(c["reconciled_on_key"] for c in claims), len(rows)),
        "errors": [r["id"] for r in rows if r["errors"]],
    }


def _review(rows: list[Row], passages: dict[str, PassageRow]) -> list[Row]:
    # Send only emitted sentences and source context to the checker. Never pad with invented claims.
    review = []
    for row in rows:
        result = row["commentary"]
        if result["status"] in {"reconciled", "directional"}:
            attempt = result["attempts"][-1]
            p = passages[attempt["passage_id"]]
            review.append(
                {
                    **{k: row[k] for k in ("id", "question", "issuer", "line", "accession", "form", "period_end")},
                    "passage_id": p.passage_id,
                    "headings": p.headings,
                    "text": p.text,
                    "claim": attempt["sentence"],
                }
            )
    return review[:30]


def evaluate(workspace: Path, output: Path) -> bool:
    """Run once on the sealed workspace. Low coverage and crashes stay in the denominator."""
    if not (DATA / "manifest.json").is_file() or not (workspace / "evidence.sqlite").is_file():
        raise ValueError("Missing held-out manifest or evidence database")
    prompts = DATA / "commentary_questions.jsonl"
    key = DATA / "commentary_labels.jsonl"
    questions = [Question.model_validate(r) for r in _rows(prompts).values()]
    if len(questions) < 60 or any(not q.id.strip() or not q.question.strip() or q.line not in LINES for q in questions):
        raise ValueError("Expected at least 60 valid H-2 line questions")
    rows, passages, times = _run(workspace, questions)
    review = _review(rows, passages)
    labels = _rows(key)
    if labels.keys() != {q.id for q in questions}:
        raise ValueError("H-2 question and label IDs differ")
    for row in rows:
        _score(row, labels[row["id"]], passages)
    summary = {
        "version": FROZEN_VERSION,
        "split": "H-2",
        "input_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in (prompts, key)},
        "label_status": "labels prepared by the implementing model, not independently checked",
        "review_candidates": len(review),
        "review_shortfall": 30 - len(review),
        "R4": "unrun (no recorded vectors)",
        "R5": "unrun (no recorded reranker)",
        **_summary(rows),
    }
    timings = {
        s: {"index_total_ms": sum(t["index_ms"]), "search": latency(t["search_ms"]) if t["search_ms"] else None}
        for s, t in times.items()
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, report in (("summary", summary), ("timings", timings)):
        (output / f"commentary_{name}.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", "utf-8")
    for name, records in (("cases", rows), ("review", review)):
        (output / f"commentary_{name}.jsonl").write_text("".join(canonical(r) + "\n" for r in records), "utf-8")
    return True
