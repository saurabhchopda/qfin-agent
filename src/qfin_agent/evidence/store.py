"""Append-only SQLite store with strict point-in-time reads.

Eligibility is decided once, in SQL, before anything is ranked, counted, cached or shown. An
`EvidenceView` holds only eligible rows, so later code has nothing ineligible to leak.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from qfin_agent.evidence.models import Concept, DocumentCard, DocumentVersion, Fact, Issuer
from qfin_agent.models.schemas import OHLCVBar
from qfin_agent.rag.retriever import Passage

_SCHEMA = """
CREATE TABLE IF NOT EXISTS issuers (issuer_id TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, issuer TEXT NOT NULL REFERENCES issuers,
    family_id TEXT NOT NULL, revision INTEGER NOT NULL,
    published_at TEXT, available_at TEXT, content_sha256 TEXT NOT NULL, body TEXT NOT NULL,
    UNIQUE (family_id, revision)
);
CREATE TABLE IF NOT EXISTS bars (
    issuer TEXT NOT NULL REFERENCES issuers, session TEXT NOT NULL, revision INTEGER NOT NULL,
    published_at TEXT, available_at TEXT, body TEXT NOT NULL,
    PRIMARY KEY (issuer, session, revision)
);
"""
_IMMUTABLE = """
CREATE TRIGGER IF NOT EXISTS {table}_no_{verb} BEFORE {verb} ON {table}
BEGIN SELECT RAISE(ABORT, 'evidence is append-only'); END;
"""


class EvidenceConflict(ValueError):
    """The same identifier arrived with different content."""


def _utc(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        raise ValueError("timestamps need a time zone")
    # Fixed-width UTC text sorts the same way as time.
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _digest(body: str) -> str:
    return hashlib.sha256(body.encode()).hexdigest()


class EvidenceView(BaseModel):
    """Everything about one issuer that was usable at `as_of`, with corrections resolved."""

    model_config = ConfigDict(frozen=True)

    issuer: Issuer
    as_of: datetime
    documents: list[DocumentVersion]
    corpus_sha256: str

    def fact(self, concept: Concept, months: int, period_end: date, scope: str = "consolidated") -> list[Fact]:
        """Return one current fact per document family, most recently available first.

        A partial amendment replaces only the cells it restates; other cells keep their last version.
        """
        newest: dict[str, tuple[DocumentVersion, Fact]] = {}
        for doc in sorted(self.documents, key=lambda d: d.revision):
            for fact in doc.facts:
                if (fact.concept, fact.months, fact.period_end, fact.scope) == (concept, months, period_end, scope):
                    newest[doc.family_id] = (doc, fact)
        ranked = sorted(newest.values(), key=lambda pair: (pair[0].available_at, pair[0].doc_id), reverse=True)
        return [fact for _, fact in ranked]

    def periods(self, concept: Concept, scope: str = "consolidated") -> list[tuple[date, int]]:
        """Return (period_end, months) pairs that report `concept`, newest first."""
        found = {
            (f.period_end, f.months)
            for d in self.documents
            for f in d.facts
            if f.concept == concept and f.scope == scope
        }
        return sorted(found, key=lambda p: (p[0], -p[1]), reverse=True)

    def passages(self) -> list[Passage]:
        """Return passages, dropping any that a later eligible revision restated under the same section."""
        newest: dict[tuple[str, str], int] = {}
        for doc in self.documents:
            for p in doc.passages:
                key = (doc.family_id, p.section or p.passage_id)
                newest[key] = max(newest.get(key, 0), doc.revision)
        return [
            p.model_copy(update={"published_at": doc.published_at, "available_at": doc.available_at})
            for doc in self.documents
            for p in doc.passages
            if newest[(doc.family_id, p.section or p.passage_id)] == doc.revision
        ]

    def document(self, doc_id: str) -> DocumentVersion:
        return next(d for d in self.documents if d.doc_id == doc_id)

    def card(self, doc_id: str) -> DocumentCard:
        doc = self.document(doc_id)
        fields = doc.model_dump(include=set(DocumentCard.model_fields))
        return DocumentCard(**fields, content_sha256=_digest(doc.model_dump_json()))


class EvidenceStore:
    """Writes are inserts only. Re-sending an identical record is a no-op."""

    def __init__(self, path: Path | str = ":memory:"):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)
        for table in ("issuers", "documents", "bars"):
            for verb in ("UPDATE", "DELETE"):
                self._db.execute(_IMMUTABLE.format(table=table, verb=verb))
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Commit every insert inside at once, or none of them."""
        if self._db.in_transaction:
            yield
            return
        with self._db:
            self._db.execute("BEGIN")
            yield

    def add_issuer(self, issuer: Issuer) -> bool:
        return self._insert("issuers", {"issuer_id": issuer.issuer_id}, {"body": issuer.model_dump_json()})

    def add_document(self, doc: DocumentVersion) -> bool:
        """Insert one version. Returns False for an exact duplicate; raises if content differs."""
        body = doc.model_dump_json()
        return self._insert(
            "documents",
            {"doc_id": doc.doc_id},
            {
                "issuer": doc.issuer,
                "family_id": doc.family_id,
                "revision": doc.revision,
                "published_at": _utc(doc.published_at),
                "available_at": _utc(doc.available_at),
                "content_sha256": _digest(body),
                "body": body,
            },
        )

    def add_bars(
        self,
        issuer: str,
        bars: Iterable[tuple[OHLCVBar, datetime | None, datetime | None]],
        revision: int = 1,
    ) -> int:
        """Insert (bar, published_at, available_at) rows and return how many were new."""
        with self.transaction():
            return sum(
                self._insert(
                    "bars",
                    {"issuer": issuer, "session": str(bar.timestamp.date()), "revision": revision},
                    {"published_at": _utc(published), "available_at": _utc(available), "body": bar.model_dump_json()},
                )
                for bar, published, available in bars
            )

    def _insert(self, table: str, key: dict[str, object], values: dict[str, object]) -> bool:
        row = {**key, **values}
        where = " AND ".join(f"{name} = ?" for name in key)
        # Identifiers come from this module, never from callers.
        existing = self._db.execute(
            f"SELECT {', '.join(values)} FROM {table} WHERE {where}",  # noqa: S608
            tuple(key.values()),
        ).fetchone()
        if existing is not None:
            if tuple(existing) == tuple(values.values()):
                return False
            raise EvidenceConflict(f"{table} {tuple(key.values())} already exists with different content")
        marks = ", ".join("?" for _ in row)
        with self.transaction():
            self._db.execute(
                f"INSERT INTO {table} ({', '.join(row)}) VALUES ({marks})",  # noqa: S608
                tuple(row.values()),
            )
        return True

    def issuers(self) -> list[Issuer]:
        rows = self._db.execute("SELECT body FROM issuers ORDER BY issuer_id")
        return [Issuer.model_validate_json(body) for (body,) in rows]

    def document(self, doc_id: str) -> DocumentVersion | None:
        """Return one stored version whatever its dates. For maintenance only: analysis goes through `view`."""
        row = self._db.execute("SELECT body FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        return DocumentVersion.model_validate_json(row[0]) if row else None

    def view(self, issuer: Issuer, as_of: datetime) -> EvidenceView:
        """Return documents both published and available by `as_of`. Unknown times are never eligible."""
        cutoff = _utc(as_of)
        rows = self._db.execute(
            "SELECT content_sha256, body FROM documents WHERE issuer = ? AND published_at IS NOT NULL "
            "AND available_at IS NOT NULL AND published_at <= ? AND available_at <= ? ORDER BY doc_id",
            (issuer.issuer_id, cutoff, cutoff),
        ).fetchall()
        return EvidenceView(
            issuer=issuer,
            as_of=as_of.astimezone(UTC),
            documents=[DocumentVersion.model_validate_json(body) for _, body in rows],
            corpus_sha256=_digest(json.dumps([sha for sha, _ in rows])),
        )

    def bars(self, issuer: str, as_of: datetime) -> Sequence[OHLCVBar]:
        """Return the newest eligible revision of each session, oldest session first."""
        cutoff = _utc(as_of)
        rows = self._db.execute(
            "SELECT body, MAX(revision) FROM bars WHERE issuer = ? AND published_at IS NOT NULL "
            "AND available_at IS NOT NULL AND published_at <= ? AND available_at <= ? "
            "GROUP BY session ORDER BY session",
            (issuer, cutoff, cutoff),
        )
        return [OHLCVBar.model_validate_json(body) for body, _ in rows]
