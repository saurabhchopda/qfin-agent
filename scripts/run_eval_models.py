"""Run the two local models: tune on development questions, then record outputs for offline replay.

    uv sync --extra dense
    uv run python scripts/run_eval_models.py --models DIR tune     # development questions only
    uv run python scripts/run_eval_models.py --models DIR record   # writes evals/recorded
    uv run python scripts/run_eval_models.py --models DIR latency  # run on an idle machine

Both models are open weights (Apache-2.0), pinned by revision and hash, and run on the CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
import urllib.request
from itertools import product
from pathlib import Path

from qfin_agent.evals.dataset import Dataset
from qfin_agent.evals.experiment import METHODS, Experiment, Settings, indexed_text, score
from qfin_agent.rag.embeddings import RecordedEmbedder
from qfin_agent.rag.local_models import OnnxEmbedder, OnnxReader, RecordingReader

ROOT = Path(__file__).resolve().parent.parent / "evals"
MODELS = {
    "embedder": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        {
            "model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
            "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        },
    ),
    "reader": (
        "cross-encoder/ms-marco-MiniLM-L6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        {
            "model.onnx": "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a",
            "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        },
    ),
}
THRESHOLDS = tuple(float(t) for t in range(-10, 10))
CLAIMS = (1, 2, 3)


def fetch(folder: Path) -> None:
    for role, (name, revision, hashes) in MODELS.items():
        for file, expected in hashes.items():
            target = folder / role / file
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                prefix = "onnx/" if file == "model.onnx" else ""
                url = f"https://huggingface.co/{name}/resolve/{revision}/{prefix}{file}"
                urllib.request.urlretrieve(url, target)
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise SystemExit(f"{target} does not match its pinned hash")


def load(folder: Path) -> tuple[OnnxEmbedder, RecordingReader]:
    names = {role: f"{name}@{revision[:8]}" for role, (name, revision, _) in MODELS.items()}
    return (
        OnnxEmbedder(folder / "embedder", names["embedder"]),
        RecordingReader(OnnxReader(folder / "reader", names["reader"])),
    )


def tune(folder: Path) -> None:
    """Choose settings by correct outcomes on development questions, averaged over retrieval methods."""
    embedder, reader = load(folder)
    data = Dataset(ROOT)
    labels = data.labels()
    trials = []
    for index in ("body", "heading"):
        base = Settings(index=index, simple_threshold=0, simple_claims=1, graph_threshold=0)
        experiment = Experiment(data, base, embedder, reader)
        retrieved = {
            (o.method, o.question.id): o for o in experiment.observe("dev", methods=METHODS, answerers=("graph",))
        }
        grid = [("graph", t, 1) for t in THRESHOLDS] + [("simple", t, n) for t, n in product(THRESHOLDS, CLAIMS)]
        for answerer, threshold, claims in grid:
            experiment.settings = base.model_copy(
                update={"simple_threshold": threshold, "graph_threshold": threshold, "simple_claims": claims}
            )
            correct = {method.value: 0 for method in METHODS}
            for (method, qid), o in retrieved.items():
                by_id = {p.passage_id: p for p in o.eligible}
                passages = [by_id[i] for i in o.retrieved]
                response = experiment.answer(o.question.question, passages, answerer)
                scored = score(o.model_copy(update={"response": response, "answerer": answerer}), labels[qid])
                correct[method.value] += scored["correct"]
            trials.append(
                {"index": index, "answerer": answerer, "threshold": threshold, "claims": claims, "correct": correct}
            )

    def best(answerer: str, index: str) -> dict:
        mine = [t for t in trials if t["answerer"] == answerer and t["index"] == index]
        return max(mine, key=lambda t: (sum(t["correct"].values()), t["threshold"], -t["claims"]))

    def total(index: str) -> int:
        return sum(sum(best(a, index)["correct"].values()) for a in ("simple", "graph"))

    index = max(("body", "heading"), key=total)
    simple, graph = best("simple", index), best("graph", index)
    settings = Settings(
        index=index,
        simple_threshold=simple["threshold"],
        simple_claims=simple["claims"],
        graph_threshold=graph["threshold"],
    )
    note = "Chosen on 19 development questions. `correct` counts are out of 19 per retrieval method."
    body = {"note": note, "settings": settings.model_dump(), "trials": trials}
    (ROOT / "settings.json").write_text(json.dumps(body, indent=1) + "\n", "utf-8")
    print(json.dumps(settings.model_dump()), "\nsimple", simple["correct"], "graph", graph["correct"])


def record(folder: Path) -> None:
    """Run both splits once to capture every model output that a replay needs, and time each stage."""
    embedder, reader = load(folder)
    data = Dataset(ROOT)
    settings = Settings(**json.loads((ROOT / "settings.json").read_text("utf-8"))["settings"])
    texts = [indexed_text(p, settings.index) for rows in data.passages.values() for p in rows]
    texts = list(dict.fromkeys([*texts, *(q.question for q in data.questions)]))
    (ROOT / "recorded").mkdir(exist_ok=True)
    vectors = ROOT / "recorded" / "embeddings.npz"
    RecordedEmbedder.save(vectors, embedder.model_id, texts, embedder.embed(texts))
    # Replaying from the saved float16 vectors keeps this run and later replays identical.
    experiment = Experiment(data, settings, RecordedEmbedder(vectors), reader)
    for split in ("dev", "test"):
        for period_filter in (False, True):
            experiment.observe(split, period_filter=period_filter)
    reader.save(ROOT / "recorded" / "reader_scores.npz")


def latency(folder: Path) -> None:
    """Time live retrieval and reading per held-out question, with passage vectors already indexed."""
    embedder, _ = load(folder)
    reader = OnnxReader(folder / "reader", "reader")
    data = Dataset(ROOT)
    settings = Settings(**json.loads((ROOT / "settings.json").read_text("utf-8"))["settings"])
    experiment = Experiment(data, settings, embedder, reader)
    questions = [q for q in data.questions if q.split == "test"]
    pools = {q.id: data.eligible(data.route(q.question), q.as_of) for q in questions}
    started = time.perf_counter()
    for q in questions:  # Build every index first so only query work is timed.
        for method in METHODS:
            experiment.retrieve(q.question, pools[q.id], method)
    index_seconds = time.perf_counter() - started
    timings: dict[str, list[float]] = {}
    for q in questions:
        for method in METHODS:
            start = time.perf_counter()
            passages = experiment.retrieve(q.question, pools[q.id], method)
            timings.setdefault(f"retrieve_{method.value}", []).append(time.perf_counter() - start)
        for answerer in ("simple", "graph"):
            start = time.perf_counter()
            experiment.answer(q.question, passages, answerer)
            timings.setdefault(f"answer_{answerer}", []).append(time.perf_counter() - start)
    body = {
        "note": "Milliseconds per held-out question, one at a time, models on the CPU. API cost: none.",
        "questions": len(questions),
        "environment": f"{platform.machine()}, {os.cpu_count()} CPUs, Python {platform.python_version()}",
        "index_seconds": round(index_seconds, 1),
        "ms": {
            k: {"median": round(statistics.median(v) * 1e3, 2), "p95": round(sorted(v)[int(0.95 * len(v))] * 1e3, 2)}
            for k, v in timings.items()
        },
    }
    (ROOT / "latency.json").write_text(json.dumps(body, indent=2) + "\n", "utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("command", choices=("tune", "record", "latency"))
    args = parser.parse_args()
    fetch(args.models)
    {"tune": tune, "record": record, "latency": latency}[args.command](args.models)


if __name__ == "__main__":
    main()
