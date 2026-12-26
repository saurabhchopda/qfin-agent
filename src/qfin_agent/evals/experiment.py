"""Run the predeclared retrieval experiment. Answers are produced first; the key is opened to score them."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from qfin_agent.evals import FROZEN_VERSION
from qfin_agent.evals.dataset import Dataset, FiledPassage, Label, Question, Split, file_sha256, supporting
from qfin_agent.evals.slices import robustness_cases, structured_cases
from qfin_agent.evals.synthesis import Reader, Response, graph_response, simple_response
from qfin_agent.rag.embeddings import Embedder, RecordedEmbedder
from qfin_agent.rag.local_models import RecordedReader
from qfin_agent.rag.retriever import PassageRetriever, RetrievalMethod
from qfin_agent.runs import digest

Answerer = Literal["simple", "graph"]
METHODS = tuple(RetrievalMethod)
ANSWERERS: tuple[Answerer, ...] = ("simple", "graph")


class Settings(BaseModel):
    """Everything the experiment may tune, plus the constants it may not."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: Literal["body", "heading"]
    simple_threshold: float
    simple_claims: int
    graph_threshold: float
    top_k: int = 5
    rrf_k: int = 60


class Observation(BaseModel):
    """What one system did with one question. Contains nothing from the answer key."""

    question: Question
    method: RetrievalMethod
    answerer: Answerer
    period_filter: bool
    run_id: str
    issuer: str | None
    fiscal_years: list[int]
    eligible: list[FiledPassage]
    retrieved: list[str]
    response: Response


class Experiment:
    def __init__(self, data: Dataset, settings: Settings, embedder: Embedder, reader: Reader):
        self.data, self.settings, self._embedder, self._reader = data, settings, embedder, reader
        self._retrievers: dict[str, PassageRetriever] = {}

    def retrieve(self, question: str, eligible: Sequence[FiledPassage], method: RetrievalMethod) -> list[FiledPassage]:
        by_id = {p.passage_id: p for p in eligible}
        key = digest(list(by_id))
        if key not in self._retrievers:
            self._retrievers[key] = PassageRetriever(
                [p.model_copy(update={"text": indexed_text(p, self.settings.index)}) for p in eligible],
                self._embedder,
                self.settings.rrf_k,
            )
        hits = self._retrievers[key].retrieve(question, self.settings.top_k, method)
        return [by_id[p.passage_id] for p, _ in hits]

    def answer(self, question: str, passages: Sequence[FiledPassage], answerer: Answerer) -> Response:
        s = self.settings
        if answerer == "graph":
            return graph_response(question, passages, self._reader, threshold=s.graph_threshold)
        return simple_response(
            question, passages, self._reader, threshold=s.simple_threshold, max_claims=s.simple_claims
        )

    def observe(
        self,
        split: Split,
        *,
        methods: Iterable[RetrievalMethod] = METHODS,
        answerers: Iterable[Answerer] = ANSWERERS,
        period_filter: bool = False,
    ) -> list[Observation]:
        out = []
        for method in methods:
            for question in (q for q in self.data.questions if q.split == split):
                route = self.data.route(question.question)
                eligible = self.data.eligible(route, question.as_of, period_filter=period_filter)
                passages = self.retrieve(question.question, eligible, method)
                for answerer in answerers:
                    out.append(
                        Observation(
                            question=question,
                            method=method,
                            answerer=answerer,
                            period_filter=period_filter,
                            run_id=self._run_id(method, answerer, period_filter),
                            issuer=route.issuer,
                            fiscal_years=route.fiscal_years,
                            eligible=eligible,
                            retrieved=[p.passage_id for p in passages],
                            response=self.answer(question.question, passages, answerer),
                        )
                    )
        return out

    def _run_id(self, method: str, answerer: str, period_filter: bool) -> str:
        models = [m.model_id.removeprefix("recorded:") for m in (self._embedder, self._reader)]
        corpus = file_sha256(self.data.folder / "manifest.json")
        return "eval-" + digest([FROZEN_VERSION, corpus, self.settings, models, method, answerer, period_filter])[:12]


def indexed_text(passage: FiledPassage, index: str) -> str:
    return f"{passage.section}. {passage.text}" if index == "heading" else passage.text


def score(observation: Observation, label: Label) -> dict[str, Any]:
    """Compare one answer with the key and name the first stage that failed."""
    o, claims = observation, observation.response.claims
    groups = [supporting(point, label, o.eligible) for point in label.points]
    accepted = set().union(*groups)
    quoted = [
        any(phrase in c.quote for c in claims if c.passage_id in group for phrase in point)
        for point, group in zip(label.points, groups, strict=True)
    ]
    unsupported = sum(c.passage_id not in accepted for c in claims)
    routed = o.issuer == label.issuer and o.fiscal_years == label.fiscal_years
    complete = bool(groups) and all(group & set(o.retrieved) for group in groups)
    if not label.answerable:
        correct = not claims
        failure = None if correct else "answered_unanswerable"
    else:
        correct = all(quoted) and not unsupported
        stages = (("routing", routed), ("retrieval", complete), ("extraction", all(quoted)), ("generation", correct))
        failure = next((name for name, passed in stages if not passed), None)
    return {
        "id": o.question.id,
        "slice": o.question.slice,
        "style": o.question.style,
        "issuer": label.issuer,
        "question": o.question.question,
        "as_of": o.question.as_of.isoformat(),
        "method": o.method.value,
        "answerer": o.answerer,
        "period_filter": o.period_filter,
        "run_id": o.run_id,
        "eligible_documents": sorted({p.doc_id for p in o.eligible}),
        "eligible_passages": len(o.eligible),
        "retrieved": o.retrieved,
        "expected": {
            "answerable": label.answerable,
            "points": [{"phrases": p, "passages": sorted(g)} for p, g in zip(label.points, groups, strict=True)],
            "reason": label.reason,
        },
        "observed": {
            "abstained": not claims,
            "quotes": [{"passage_id": c.passage_id, "quote": c.quote} for c in claims],
            "note": o.response.note,
        },
        "evidence_complete": complete,
        "unsupported_claims": unsupported,
        "correct": correct,
        "failure": failure,
    }


def mcnemar(first: Sequence[bool], second: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test. Only pairs on which the two systems differ carry information."""
    only_first = sum(a and not b for a, b in zip(first, second, strict=True))
    only_second = sum(b and not a for a, b in zip(first, second, strict=True))
    n = only_first + only_second
    tail = sum(math.comb(n, k) for k in range(min(only_first, only_second) + 1)) / 2**n
    return {"only_first": only_first, "only_second": only_second, "pairs": len(first), "p_value": min(1.0, 2 * tail)}


def summarize(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One line per method, answerer and filter, always as counts with denominators."""
    out = []
    for key in dict.fromkeys((r["method"], r["answerer"], r["period_filter"]) for r in rows):
        mine = [r for r in rows if (r["method"], r["answerer"], r["period_filter"]) == key]
        text, none = ([r for r in mine if r["slice"] == s] for s in ("text", "unanswerable"))
        out.append(
            {
                "method": key[0],
                "answerer": key[1],
                "period_filter": key[2],
                "run_id": mine[0]["run_id"],
                "fully_supported": _count(text, "correct"),
                "evidence_complete_at_5": _count(text, "evidence_complete"),
                "abstained_on_answerable": sum(r["observed"]["abstained"] for r in text),
                "unsupported_quotations": sum(r["unsupported_claims"] for r in text),
                "quotations": sum(len(r["observed"]["quotes"]) for r in text),
                "correct_abstentions": _count(none, "correct"),
                "by_style": {s: _count([r for r in text if r["style"] == s], "correct") for s in _styles(text)},
                "failures": dict(sorted(Counter(r["failure"] for r in text if r["failure"]).items())),
            }
        )
    return out


def _styles(rows: Sequence[dict[str, Any]]) -> list[str]:
    return sorted({r["style"] for r in rows})


def _count(rows: Sequence[dict[str, Any]], field: str) -> str:
    return f"{sum(bool(r[field]) for r in rows)}/{len(rows)}"


def compare(rows: Sequence[dict[str, Any]], first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Pair two systems on the answerable text questions."""

    def outcomes(system: dict[str, Any]) -> dict[str, bool]:
        mine = [r for r in rows if r["slice"] == "text" and all(r[k] == v for k, v in system.items())]
        return {r["id"]: r["correct"] for r in mine}

    a, b = outcomes(first), outcomes(second)
    result = mcnemar([a[k] for k in a], [b[k] for k in a])
    differ = {k: "first" if a[k] else "second" for k in a if a[k] != b[k]}
    return {"first": first, "second": second, **result, "disagreements": differ}


def load_recorded(folder: Path) -> Experiment:
    """Replay the recorded model outputs. Needs neither network access nor the models."""
    settings = Settings(**json.loads((folder / "settings.json").read_text("utf-8"))["settings"])
    vectors, scores = folder / "recorded" / "embeddings.npz", folder / "recorded" / "reader_scores.npz"
    return Experiment(Dataset(folder), settings, RecordedEmbedder(vectors), RecordedReader(scores))


def evaluate(experiment: Experiment, split: Split) -> dict[str, Any]:
    """Produce every answer, then open the key and score."""
    observations = [*experiment.observe(split), *experiment.observe(split, period_filter=True)]
    data = experiment.data
    labels = data.labels()
    rows = [score(o, labels[o.question.id]) for o in observations]
    key = json.loads((data.folder / "labels.json").read_text("utf-8"))
    structured = structured_cases(data.folder, split, key["structured"])
    robustness = robustness_cases(data.folder, split, key["robustness"])

    def system(method: str, answerer: str, period_filter: bool = False) -> dict[str, Any]:
        return {"method": method, "answerer": answerer, "period_filter": period_filter}

    summary = {
        "split": split,
        "code": FROZEN_VERSION,
        "settings": experiment.settings.model_dump(),
        "label_provenance": key["provenance"],
        "systems": summarize(rows),
        "comparisons": {
            "primary_hybrid_vs_lexical": compare(rows, system("lexical", "graph"), system("hybrid", "graph")),
            "dense_vs_lexical": compare(rows, system("lexical", "graph"), system("dense", "graph")),
            "graph_vs_simple_on_lexical_evidence": compare(
                rows, system("lexical", "simple"), system("lexical", "graph")
            ),
            "ablation_hybrid_vs_lexical_with_period_filter": compare(
                rows, system("lexical", "graph", True), system("hybrid", "graph", True)
            ),
            "period_filter_vs_none_on_lexical": compare(
                rows, system("lexical", "graph"), system("lexical", "graph", True)
            ),
        },
        "structured_arithmetic": _count(structured, "correct"),
        "awkward_evidence": _count(robustness, "correct"),
        "language_model_comparison": {
            "status": "unrun",
            "reason": "No language model was called. The provider path is covered by tests with an injected provider.",
        },
    }
    return {"summary": summary, "cases": rows, "structured": structured, "robustness": robustness}


def rendered(result: dict[str, Any]) -> dict[str, str]:
    """File name to content for the published results. Nothing in them varies between identical runs."""
    rows = [*result["cases"], *result["structured"], *result["robustness"]]
    lines = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows)
    summary = json.dumps(result["summary"], indent=2)
    return {"summary.json": summary + "\n", "cases.jsonl": "\n".join(lines) + "\n"}


def write_results(result: dict[str, Any], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, body in rendered(result).items():
        (folder / name).write_text(body, "utf-8")


def differences(result: dict[str, Any], folder: Path) -> list[str]:
    """Names of published files that this run does not reproduce exactly."""
    return [name for name, body in rendered(result).items() if (folder / name).read_text("utf-8") != body]


def table(summary: dict[str, Any]) -> str:
    """Plain-text table for a terminal."""
    lines = [
        f"Split: {summary['split']}. Counts over text questions, except abstentions over unanswerable ones.",
        f"{'method':<9}{'answerer':<10}{'years':<10}{'supported':>10}{'evidence@5':>12}{'unsupported':>13}"
        f"{'abstained ok':>14}",
    ]
    for s in summary["systems"]:
        years = "filtered" if s["period_filter"] else "all"
        unsupported = f"{s['unsupported_quotations']}/{s['quotations']}"
        lines.append(
            f"{s['method']:<9}{s['answerer']:<10}{years:<10}{s['fully_supported']:>10}"
            f"{s['evidence_complete_at_5']:>12}{unsupported:>13}{s['correct_abstentions']:>14}"
        )
    for name, c in summary["comparisons"].items():
        lines.append(
            f"{name}: only first {c['only_first']}, only second {c['only_second']}, exact p = {c['p_value']:.3f}"
        )
    lines.append(f"structured arithmetic: {summary['structured_arithmetic']}")
    lines.append(f"awkward evidence: {summary['awkward_evidence']}")
    lines.append(f"language model comparison: {summary['language_model_comparison']['status']}")
    return "\n".join(lines)
