"""Embedding backends behind one small protocol."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from pydantic import SecretStr

Matrix = np.ndarray


class Embedder(Protocol):
    model_id: str

    def embed(self, texts: Sequence[str]) -> Matrix:
        """Return one L2-normalized row per text."""
        ...


def _unit(matrix: Matrix) -> Matrix:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms > 0, norms, 1)


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class OpenAIEmbedder:
    """Live embeddings. Requires a key and network access."""

    def __init__(self, model: str, api_key: SecretStr):
        from langchain_openai import OpenAIEmbeddings

        self.model_id = model
        self._client = OpenAIEmbeddings(model=model, openai_api_key=api_key, request_timeout=20, max_retries=1)

    def embed(self, texts: Sequence[str]) -> Matrix:
        return _unit(np.asarray(self._client.embed_documents(list(texts)), dtype=np.float64))


class RecordedEmbedder:
    """Replays vectors saved from a real model run. An unseen text is an error, never a guess."""

    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            self.model_id = f"recorded:{data['model_id']}"
            self._vectors = dict(zip(data["keys"].tolist(), data["vectors"].astype(np.float64), strict=True))

    def embed(self, texts: Sequence[str]) -> Matrix:
        try:
            return _unit(np.stack([self._vectors[text_key(t)] for t in texts]))
        except KeyError as exc:
            raise LookupError("text has no recorded embedding; rerun the recording step") from exc

    @staticmethod
    def save(path: Path, model_id: str, texts: Sequence[str], vectors: Matrix) -> None:
        keys = np.asarray([text_key(t) for t in texts])
        np.savez_compressed(path, model_id=np.asarray(model_id), keys=keys, vectors=vectors.astype(np.float16))
