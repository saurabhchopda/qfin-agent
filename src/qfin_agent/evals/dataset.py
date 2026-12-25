"""Evaluation data: questions, a separate answer key, and a frozen filing corpus."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from qfin_agent.evidence.models import Issuer
from qfin_agent.questions import is_named
from qfin_agent.rag.retriever import Passage
from qfin_agent.sec import first_usable

Split = Literal["dev", "test"]
FROZEN = ("corpus.jsonl", "filings.json", "questions.json", "labels.json", "structured.json", "robustness.json")


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Question(_Frozen):
    """Everything a system under test may see."""

    id: str
    split: Split
    slice: Literal["text", "unanswerable"]
    style: str
    as_of: datetime
    question: str


class Label(_Frozen):
    """The answer key. Each point is met by any one of its phrases, quoted from an accepted document."""

    issuer: str
    fiscal_years: list[int]
    answerable: bool
    points: list[list[str]] = []
    documents: list[str] = []
    reason: str = ""


class Route(_Frozen):
    issuer: str | None
    fiscal_years: list[int]


class FiledPassage(Passage):
    fiscal_year: int


class Dataset:
    """Loads the frozen files and refuses to run if any of them changed."""

    def __init__(self, folder: Path, *, verify: bool = True):
        self.folder = folder
        if verify:
            self._verify()
        meta = self._json("filings.json")
        filings = {f["doc_id"]: f for f in meta["filings"]}
        self.issuers = [
            Issuer(issuer_id=t, ticker=t, name=next(f["name"] for f in meta["filings"] if f["issuer"] == t), aliases=a)
            for t, a in meta["aliases"].items()
        ]
        self.questions = [Question(**q) for q in self._json("questions.json")["questions"]]
        self.passages: dict[str, list[FiledPassage]] = {}
        for line in (folder / "corpus.jsonl").read_text("utf-8").splitlines():
            row = json.loads(line)
            filing = filings[row["doc_id"]]
            accepted = datetime.fromisoformat(filing["accepted_at"])
            self.passages.setdefault(filing["issuer"], []).append(
                FiledPassage(
                    passage_id=row["passage_id"],
                    doc_id=row["doc_id"],
                    issuer=filing["issuer"],
                    section=row["heading"],
                    text=row["text"],
                    fiscal_year=filing["fiscal_year"],
                    period_end=date.fromisoformat(filing["period_end"]),
                    published_at=accepted,
                    available_at=first_usable(accepted),
                )
            )

    def _json(self, name: str) -> dict:
        return json.loads((self.folder / name).read_text("utf-8"))

    def _verify(self) -> None:
        manifest = self._json("manifest.json")["sha256"]
        changed = [name for name in FROZEN if manifest.get(name) != file_sha256(self.folder / name)]
        if changed:
            raise ValueError(f"frozen evaluation files changed: {', '.join(changed)}")

    def labels(self) -> dict[str, Label]:
        """Read the key. Only the scorer calls this, after every answer exists."""
        return {k: Label(**v) for k, v in self._json("labels.json")["labels"].items()}

    def route(self, question: str) -> Route:
        named = [i.issuer_id for i in self.issuers if is_named(i, question)]
        years = list(dict.fromkeys(int(y) for y in re.findall(r"\b(20\d\d)\b", question)))
        return Route(issuer=named[0] if len(named) == 1 else None, fiscal_years=years)

    def eligible(self, route: Route, as_of: datetime, *, period_filter: bool = False) -> list[FiledPassage]:
        """Return one issuer's passages usable at `as_of`, before anything is ranked or counted."""
        rows = self.passages.get(route.issuer or "", [])
        rows = [p for p in rows if p.available_at and p.available_at <= as_of]
        return [p for p in rows if p.fiscal_year in route.fiscal_years] if period_filter else rows


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def supporting(point: Sequence[str], label: Label, passages: Sequence[Passage]) -> set[str]:
    """Passage IDs that contain one of the phrases in an accepted document."""
    return {p.passage_id for p in passages if p.doc_id in label.documents and any(phrase in p.text for phrase in point)}
