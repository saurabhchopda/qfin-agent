"""D4 only. Replay lexical rankings on the frozen Item 7 corpus before opening either key."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import statistics
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise, zip_longest
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from qfin_agent.evals.dataset import Dataset, FiledPassage, Question, file_sha256, supporting
from qfin_agent.evals.experiment import mcnemar
from qfin_agent.evals.synthesis import decompose
from qfin_agent.financials.registry import ROOT, load_glossary
from qfin_agent.questions import is_named
from qfin_agent.rag.embeddings import text_key
from qfin_agent.rag.retriever import PassageRetriever

EVALS = Path("evals")
D4 = EVALS / "v04/retrieval"
SYSTEMS = ("R0", "R1", "R2", "R3")
STYLES = ("filing_terms", "paraphrase", "two_part")
REPEATS = 30
type Row = dict[str, Any]
type Evidence = list[set[str]]


class Prompt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str
    style: Literal["filing_terms", "paraphrase", "two_part"]
    question: str
    as_of: str


@dataclass(frozen=True)
class Query:
    text: str
    documents: tuple[str, ...]


def questions(data: Dataset) -> dict[str, list[Question]]:
    published = [q for q in data.questions if q.split == "test" and q.slice == "text"]
    new = [
        Question(split="dev", slice="text", **Prompt.model_validate_json(line).model_dump())
        for line in (D4 / "questions.jsonl").read_text().splitlines()
    ]
    ids = {q.id for q in published + new}
    if len(published) != 35 or len(new) < 40 or len(ids) != len(published + new):
        raise ValueError("Invalid D4 sample or duplicate question ID")
    return {"published": published, "line_items": new}


class Search:
    """Index each distinct eligible document pool separately, including for decomposed queries."""

    def __init__(self, data: Dataset):
        self.data = data
        glossary = load_glossary()
        self.terms = [
            (re.compile(r"\b(?:" + "|".join(map(re.escape, phrases)) + r")\b", re.I), phrases)
            for phrases in [*glossary.lines.values(), *glossary.metrics.values()]
        ]
        self.documents: dict[str, list[FiledPassage]] = {}
        for rows in data.passages.values():
            for row in rows:
                self.documents.setdefault(row.doc_id, []).append(row)
        self.indexes: dict[tuple[str, ...], PassageRetriever] = {}

    def expand(self, text: str) -> str:
        terms = [term for pattern, phrases in self.terms if pattern.search(text) for term in phrases]
        return " ".join([text, *terms, "increased decreased driven by primarily due to"]) if terms else text

    def queries(self, q: Question, system: str) -> list[Query]:
        parts = decompose(q.question) if system == "R3" else [q.question]
        issuers = [i.issuer_id for i in self.data.issuers if is_named(i, q.question)]
        result = []
        for index, part in enumerate(parts):
            route = self.data.route(part)
            # Inherit the subject in elliptical follow-ups such as "what drove the increase in fiscal ...".
            if index and re.search(r"\b(?:them|it|the (?:increase|decrease|change)) in fiscal \d{4}\?", part, re.I):
                subjects = [m.group() for pattern, _ in self.terms if (m := pattern.search(parts[0]))]
                part += " " + " ".join(subjects)
            named = [route.issuer] if route.issuer else issuers
            docs = tuple(
                doc
                for doc, rows in self.documents.items()
                if rows[0].issuer in named
                and rows[0].available_at
                and rows[0].available_at <= q.as_of
                and (system == "R0" or rows[0].fiscal_year in route.fiscal_years)
            )
            result.append(Query(self.expand(part) if system in ("R2", "R3") else part, docs))
        return result

    def index(self, documents: tuple[str, ...]) -> None:
        self.indexes[documents] = PassageRetriever([p for doc in documents for p in self.documents[doc]])

    def rank(self, q: Question, system: str) -> list[str]:
        rankings = []
        for query in self.queries(q, system):
            # Keep every positive match for untruncated reciprocal rank.
            hits = self.indexes[query.documents].retrieve(
                query.text, top_k=sum(len(self.documents[d]) for d in query.documents)
            )
            rankings.append([p.passage_id for p, _ in hits])
        return list(dict.fromkeys(pid for group in zip_longest(*rankings) for pid in group if pid))


def replay_coverage(search: Search, sample: list[Question]) -> Row:
    """R4 needs the exact expanded per-line queries, including whitespace, in the vector archive."""
    with np.load(EVALS / "recorded/embeddings.npz", allow_pickle=False) as archive:
        keys = set(archive["keys"].tolist())
    queries = [query for q in sample for query in search.queries(q, "R3")]
    texts = {text_key(query.text) for query in queries}
    bodies = {text_key(p.text) for query in queries for doc in query.documents for p in search.documents[doc]}
    return {
        "distinct_queries": len(texts),
        "missing_queries": len(texts - keys),
        "distinct_bodies": len(bodies),
        "missing_bodies": len(bodies - keys),
    }


def evidence(data: Dataset, samples: dict[str, list[Question]]) -> dict[str, Evidence]:
    published = data.labels()
    groups = {}
    for q in samples["published"]:
        label = published[q.id]
        eligible = data.eligible(data.route(q.question), q.as_of)
        groups[q.id] = [supporting(point, label, eligible) for point in label.points]
    filings = {f["doc_id"]: f["accession"] for f in json.loads((EVALS / "filings.json").read_text())["filings"]}
    passages = {p.passage_id: p for rows in data.passages.values() for p in rows}
    prompts = {q.id: q for q in samples["line_items"]}
    for line in (D4 / "labels.jsonl").read_text().splitlines():
        label_row = json.loads(line)
        q = prompts[label_row["id"]]
        if q.id in groups or label_row["provenance"]["origin"] != "model_from_filing":
            raise ValueError(f"Duplicate label or missing provenance for {q.id}")
        groups[q.id] = []
        for point in label_row["points"]:
            accepted = set(point["passages"])
            for pid in accepted:
                p = passages[pid]
                if not (
                    point["quote"].strip()
                    and point["quote"] in p.text
                    and filings[p.doc_id] == point["accession"]
                    and p.available_at
                    and p.available_at <= q.as_of
                    and is_named(next(i for i in data.issuers if i.issuer_id == p.issuer), q.question)
                    and str(p.fiscal_year) in q.question
                ):
                    raise ValueError(f"Invalid supporting passage {pid} for {q.id}")
            groups[q.id].append(accepted)
    for sample in samples.values():
        for q in sample:
            if len(groups.get(q.id, [])) < (2 if q.style == "two_part" else 1) or not all(groups[q.id]):
                raise ValueError(f"Missing evidence for {q.id}")
    return groups


def score(ranking: list[str], groups: Evidence) -> Row:
    """Recall counts points. Precision and DCG count distinct relevant passages."""
    ranks = {pid: i for i, pid in enumerate(ranking, start=1)}
    best = [min((ranks[pid] for pid in group if pid in ranks), default=None) for group in groups]
    relevant = set.union(*groups)
    dcg = sum(1 / math.log2(i + 2) for i, pid in enumerate(ranking[:10]) if pid in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(relevant))))
    return {
        "top20": ranking[:20],
        "point_ranks": best,
        "points_at_5": sum(r is not None and r <= 5 for r in best),
        "points_at_20": sum(r is not None and r <= 20 for r in best),
        "all_at_5": all(r is not None and r <= 5 for r in best),
        "relevant_at_5": len(set(ranking[:5]) & relevant),
        "ndcg_at_10": dcg / ideal,
        "reciprocal_rank": max((1 / r for r in best if r), default=0.0),
    }


def proportion(n: int, total: int) -> Row:
    z = 1.959963984540054
    p = n / total
    center = (n + z * z / 2) / (total + z * z)
    radius = z * math.sqrt(total * p * (1 - p) + z * z / 4) / (total + z * z)
    return {"hits": n, "total": total, "rate": p, "wilson95": [max(0, center - radius), min(1, center + radius)]}


def summarize(rows: list[Row]) -> Row:
    n = len(rows)
    points = sum(len(r["evidence"]) for r in rows)
    systems = {}
    for s in SYSTEMS:
        scores = [r[s] for r in rows]
        systems[s] = {
            "recall_at_5": proportion(sum(v["points_at_5"] for v in scores), points),
            "recall_at_20": proportion(sum(v["points_at_20"] for v in scores), points),
            "precision_at_5": proportion(sum(v["relevant_at_5"] for v in scores), 5 * n),
            "ndcg_at_10": statistics.mean(v["ndcg_at_10"] for v in scores),
            "mrr": statistics.mean(v["reciprocal_rank"] for v in scores),
            "all_required_at_5": proportion(sum(v["all_at_5"] for v in scores), n),
            "reconciled_quote_rate": None,
        }
    # No prompt variants in D4. Each independently worded request is its own cluster.
    pairs = {}
    for before, after in pairwise(SYSTEMS):
        wins = [r["id"] for r in rows if r[after]["all_at_5"] and not r[before]["all_at_5"]]
        losses = [r["id"] for r in rows if r[before]["all_at_5"] and not r[after]["all_at_5"]]
        test = mcnemar([r[before]["all_at_5"] for r in rows], [r[after]["all_at_5"] for r in rows])
        pairs[f"{after}_vs_{before}"] = {
            "wins": wins,
            "losses": losses,
            "delta": len(wins) - len(losses),
            "p_exact": test["p_value"],
        }
    return {"questions": n, "clusters": n, "systems": systems, "paired_all_required_at_5": pairs}


def schedule(sample: list[Question]) -> Iterable[tuple[Question, str]]:
    for i, q in enumerate(sample):
        offset = i % len(SYSTEMS)
        for system in SYSTEMS[offset:] + SYSTEMS[:offset]:
            yield q, system


def scopes(search: Search, sample: list[Question], system: str) -> list[tuple[str, ...]]:
    return sorted({query.documents for q in sample for query in search.queries(q, system)})


def by_style(rows: list[Row]) -> dict[str, list[Row]]:
    return {"all": rows, **{style: [r for r in rows if r["style"] == style] for style in STYLES}}


def verify_published(rows: list[Row]) -> None:
    """Compare ordered IDs, including the period-filtered arm. Never use saved hits to rank."""
    expected = {}
    for line in (EVALS / "results/cases.jsonl").read_text().splitlines():
        old = json.loads(line)
        if old.get("slice") == "text" and old["method"] == "lexical" and old["answerer"] == "graph":
            expected[old["id"], old["period_filter"]] = old
    for row in rows:
        for s in ("R0", "R1"):
            published = expected[row["id"], s == "R1"]
            if row[s]["top20"][:5] != published["retrieved"] or row[s]["all_at_5"] != published["evidence_complete"]:
                raise ValueError(f"{s} disagrees with the published ranking for {row['id']}")


def evaluate() -> tuple[Row, list[Row]]:
    # Dataset's default hash verification also reads the label file. Delay it until all rankings exist.
    data = Dataset(EVALS, verify=False)
    samples = questions(data)
    search = Search(data)
    rankings = {}
    for sample in samples.values():
        for s in SYSTEMS:
            for docs in scopes(search, sample, s):
                if docs not in search.indexes:
                    search.index(docs)
        for q, s in schedule(sample):
            rankings[q.id, s] = search.rank(q, s)

    paths = [
        "corpus.jsonl",
        "filings.json",
        "questions.json",
        "labels.json",
        "settings.json",
        "results/cases.jsonl",
        "recorded/embeddings.npz",
        "v04/retrieval/questions.jsonl",
        "v04/retrieval/labels.jsonl",
    ]
    hashes = {name: file_sha256(EVALS / name) for name in paths}
    frozen = json.loads((EVALS / "manifest.json").read_text())["sha256"]
    if any(hashes[name] != frozen[name] for name in paths[:4]):
        raise ValueError("Frozen D4 source changed")
    hashes["glossary.json"] = hashlib.sha256((ROOT / "glossary.json").read_bytes()).hexdigest()
    keys = evidence(data, samples)
    summary: Row = {
        "version": 1,
        "sha256": hashes,
        "reconciliation": "Unavailable. Item 7 text has no matching financial panels.",
        "R4": {"status": "unrun", "reason": "Missing exact R3 query vectors"},
        "R5": {"status": "unrun", "reason": "No recorded top-20 passage reranker"},
    }
    cases = []
    for split, sample in samples.items():
        rows = [
            {
                "id": q.id,
                "split": split,
                "style": q.style,
                "evidence": [sorted(point) for point in keys[q.id]],
                **{s: score(rankings[q.id, s], keys[q.id]) for s in SYSTEMS},
            }
            for q in sample
        ]
        if split == "published":
            verify_published(rows)
        summary[split] = {style: summarize(group) for style, group in by_style(rows).items()}
        summary["R4"][split] = replay_coverage(search, sample)
        cases.extend(rows)
    return summary, cases


def latency(values: list[float]) -> Row:
    return {
        "n": len(values),
        "median_ms": statistics.median(values),
        "p95_ms": sorted(values)[math.ceil(0.95 * len(values)) - 1],
    }


def timings() -> Row:
    data = Dataset(EVALS, verify=False)
    search = Search(data)
    report: Row = {"python": platform.python_version(), "platform": platform.platform(), "warm_repeats": REPEATS}

    def timed(job: tuple[Question, str]) -> Row:
        q, system = job
        start = perf_counter_ns()
        search.rank(q, system)
        return {"style": q.style, "system": system, "ms": (perf_counter_ns() - start) / 1e6}

    for split, sample in questions(data).items():
        index = {}
        for system in SYSTEMS:
            pools = scopes(search, sample, system)
            start = perf_counter_ns()
            for pool in pools:
                search.index(pool)
            index[system] = {"pools": len(pools), "total_ms": (perf_counter_ns() - start) / 1e6}
        report[split] = {"index": index}
        for workers in (1, 2):
            with ThreadPoolExecutor(max_workers=workers) as executor:
                jobs = list(schedule(sample))
                list(executor.map(timed, jobs))
                rows = list(executor.map(timed, jobs * REPEATS))
            report[split][f"concurrency_{workers}"] = {
                style: {s: latency([r["ms"] for r in group if r["system"] == s]) for s in SYSTEMS}
                for style, group in by_style(rows).items()
            }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Compare deterministic case records and summaries")
    mode.add_argument("--timings", action="store_true", help="Measure warm searches separately on this machine")
    args = parser.parse_args()
    if args.timings:
        (D4 / "timings.json").write_text(json.dumps(timings(), indent=2) + "\n")
        return
    results, cases = evaluate()
    files = {
        "results.json": json.dumps(results, indent=2) + "\n",
        "cases.jsonl": "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in cases),
    }
    for name, content in files.items():
        path = D4 / name
        if args.check:
            if not path.exists() or path.read_text() != content:
                raise SystemExit(f"D4 mismatch in {path}")
        else:
            path.write_text(content)
    print(f"D4 {'verified' if args.check else 'wrote'} {len(cases)} development cases")


if __name__ == "__main__":
    main()
