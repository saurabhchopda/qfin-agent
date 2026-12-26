"""Small open-weight models run on the CPU through ONNX. Needs the optional `dense` extra."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

MAX_TOKENS = 256
BATCH = 32


def pair_key(question: str, text: str) -> str:
    return hashlib.sha256(f"{question}\x1f{text}".encode()).hexdigest()[:32]


class _OnnxModel:
    def __init__(self, folder: Path, model_id: str):
        import onnxruntime
        from tokenizers import Padding, Tokenizer, Truncation

        self.model_id = model_id
        tokenizer = Tokenizer.from_file(folder / "tokenizer.json")
        tokenizer.truncation, tokenizer.padding = Truncation(MAX_TOKENS), Padding()
        self._tokenizer = tokenizer.compile()
        self._session = onnxruntime.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}

    def _batches(self, texts: Sequence[str]) -> list[list[int]]:
        """Group similar lengths together, which avoids most padding work."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        return [order[start : start + BATCH] for start in range(0, len(order), BATCH)]

    def _run(self, batch: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
        encoded = self._tokenizer.encode_batch(list(batch))
        fields = {
            "input_ids": [e.ids for e in encoded],
            "attention_mask": [e.attention_mask for e in encoded],
            "token_type_ids": [e.type_ids for e in encoded],
        }
        feed = {k: np.asarray(v, dtype=np.int64) for k, v in fields.items() if k in self._inputs}
        return self._session.run(None, feed)[0], feed["attention_mask"]


class OnnxEmbedder(_OnnxModel):
    """Mean-pooled, L2-normalized sentence embeddings."""

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows: dict[int, np.ndarray] = {}
        for batch in self._batches(texts):
            hidden, mask = self._run([texts[i] for i in batch])
            weights = mask[..., None].astype(np.float64)
            rows.update(zip(batch, (hidden * weights).sum(1) / weights.sum(1), strict=True))
        matrix = np.stack([rows[i] for i in range(len(texts))])
        return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


class OnnxReader(_OnnxModel):
    """Cross-encoder relevance of each text to a question."""

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        scores: dict[int, float] = {}
        for batch in self._batches(texts):
            logits, _ = self._run([(question, texts[i]) for i in batch])
            scores.update(zip(batch, (round(float(x), 4) for x in logits.reshape(-1)), strict=True))
        return [scores[i] for i in range(len(texts))]


class RecordedReader:
    """Replays scores saved from a real model run. An unseen pair is an error, never a guess."""

    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            self.model_id = f"recorded:{data['model_id']}"
            self._scores = dict(zip(data["keys"].tolist(), data["scores"].tolist(), strict=True))

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        try:
            return [self._scores[pair_key(question, t)] for t in texts]
        except KeyError as exc:
            raise LookupError("pair has no recorded score; rerun the recording step") from exc


class RecordingReader:
    """Wraps a live reader and keeps every score so a later run can replay it."""

    def __init__(self, inner: OnnxReader):
        self.model_id = inner.model_id
        self._inner = inner
        self.scores: dict[str, float] = {}

    def score(self, question: str, texts: Sequence[str]) -> list[float]:
        missing = [t for t in dict.fromkeys(texts) if pair_key(question, t) not in self.scores]
        if missing:
            keys = [pair_key(question, t) for t in missing]
            self.scores.update(zip(keys, self._inner.score(question, missing), strict=True))
        return [self.scores[pair_key(question, t)] for t in texts]

    def save(self, path: Path) -> None:
        keys = sorted(self.scores)
        np.savez_compressed(
            path,
            model_id=np.asarray(self.model_id),
            keys=np.asarray(keys),
            scores=np.asarray([self.scores[k] for k in keys]),
        )
