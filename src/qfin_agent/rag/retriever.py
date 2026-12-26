"""Exact lexical, dense and hybrid ranking over a small, already-eligible passage list.

Callers filter by issuer, revision and availability first. Corpus statistics are computed only
from the passages passed in, so an ineligible document cannot shift a score.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from datetime import date, datetime
from enum import StrEnum

import numpy as np
from pydantic import BaseModel, ConfigDict

from qfin_agent.rag.embeddings import Embedder

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,]\d+)*")
_COMMON = """
a an and are as at be been by did do does for from had has have how in into is it its of on or s say says that the
their there these they this to was were what when which who why will with would company management
"""
STOPWORDS = frozenset(_COMMON.split())


class Passage(BaseModel):
    """A citable span of one document version."""

    model_config = ConfigDict(frozen=True)

    passage_id: str
    doc_id: str
    issuer: str
    text: str
    title: str = ""
    source: str = ""
    section: str = ""
    scope: str = "unspecified"
    period_end: date | None = None
    published_at: datetime | None = None
    available_at: datetime | None = None


class RetrievalMethod(StrEnum):
    LEXICAL = "lexical"
    DENSE = "dense"
    HYBRID = "hybrid"


def tokenize(text: str) -> list[str]:
    """Lowercase, drop stopwords and strip a plural or verb ending."""
    tokens = []
    for token in _TOKEN.findall(text.lower()):
        if token in STOPWORDS:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if token.isalpha() and token.endswith(suffix) and len(token) - len(suffix) >= 4:
                token = token[: -len(suffix)]
                break
        tokens.append(token)
    return tokens


class BM25:
    """Okapi BM25 with the usual k1 and b defaults."""

    def __init__(self, texts: Sequence[str], k1: float = 1.2, b: float = 0.75):
        self._docs = [Counter(tokenize(t)) for t in texts]
        self._lengths = [sum(d.values()) for d in self._docs]
        self._mean = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        frequency: Counter[str] = Counter()
        for doc in self._docs:
            frequency.update(doc.keys())
        n = len(self._docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in frequency.items()}
        self._k1, self._b = k1, b

    def scores(self, query: str) -> np.ndarray:
        terms = set(tokenize(query))
        out = np.zeros(len(self._docs))
        for i, doc in enumerate(self._docs):
            norm = self._k1 * (1 - self._b + self._b * self._lengths[i] / self._mean) if self._mean else 1.0
            out[i] = math.fsum(self.idf[t] * doc[t] * (self._k1 + 1) / (doc[t] + norm) for t in terms if t in doc)
        return out


def _order(scores: np.ndarray, passages: Sequence[Passage]) -> list[int]:
    # Ties break on passage ID so the ranking never depends on input order.
    return sorted(range(len(passages)), key=lambda i: (-scores[i], passages[i].passage_id))


class PassageRetriever:
    """Ranks one eligible passage list. Build a new one whenever eligibility changes."""

    def __init__(self, passages: Sequence[Passage], embedder: Embedder | None = None, rrf_k: int = 60):
        self._passages = list(passages)
        self._bm25 = BM25([p.text for p in self._passages])
        self._embedder = embedder
        self._rrf_k = rrf_k
        self._matrix: np.ndarray | None = None

    def retrieve(
        self, query: str, top_k: int = 5, method: RetrievalMethod = RetrievalMethod.LEXICAL
    ) -> list[tuple[Passage, float]]:
        """Return up to `top_k` passages with scores, best first. Zero lexical overlap is not a match."""
        if not self._passages:
            return []
        if method == RetrievalMethod.LEXICAL:
            scores = self._bm25.scores(query)
        elif method == RetrievalMethod.DENSE:
            scores = self._dense(query)
        else:
            scores = self._fuse(query)
        ranked = _order(scores, self._passages)[:top_k]
        return [(self._passages[i], float(scores[i])) for i in ranked if scores[i] > 0]

    def _dense(self, query: str) -> np.ndarray:
        if self._embedder is None:
            raise ValueError("dense retrieval needs an embedder")
        if self._matrix is None:
            self._matrix = self._embedder.embed([p.text for p in self._passages])
        return self._matrix @ self._embedder.embed([query])[0]

    def _fuse(self, query: str) -> np.ndarray:
        """Reciprocal rank fusion: score scales differ, ranks do not."""
        fused = np.zeros(len(self._passages))
        for scores in (self._bm25.scores(query), self._dense(query)):
            for rank, i in enumerate(_order(scores, self._passages), start=1):
                if scores[i] > 0:
                    fused[i] += 1 / (self._rrf_k + rank)
        return fused
