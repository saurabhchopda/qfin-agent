"""Append-only SEC evidence with separate public and workspace clocks."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Collection, Sequence
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Literal

from pydantic import Field

from qfin_agent.evidence.store import EvidenceConflict, _utc
from qfin_agent.financials.contracts import Entity, FactRow, FilingRef, Finding, PassageRow, RawFact, Record, fact_id
from qfin_agent.financials.quality import quality_checks
from qfin_agent.financials.registry import ConceptMap, load_concepts
from qfin_agent.runs import canonical, digest

_SCHEMA = """
CREATE TABLE IF NOT EXISTS fin_schema (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS fin_ingests (
    ingest_seq INTEGER PRIMARY KEY, kind TEXT NOT NULL CHECK (kind IN ('bundle','facts','disclosures')),
    cik INTEGER, status TEXT NOT NULL CHECK (status IN ('complete','partial')),
    started_at TEXT NOT NULL, finished_at TEXT NOT NULL, input_sha256 TEXT NOT NULL, counts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS fin_objects (
    sha256 TEXT PRIMARY KEY, url TEXT NOT NULL, retrieved_at TEXT NOT NULL, bytes INTEGER NOT NULL,
    ingest_seq INTEGER NOT NULL REFERENCES fin_ingests
);
CREATE TABLE IF NOT EXISTS fin_entities (
    cik INTEGER NOT NULL, ingest_seq INTEGER NOT NULL REFERENCES fin_ingests, issuer_id TEXT NOT NULL,
    name TEXT NOT NULL, tickers TEXT NOT NULL, former_names TEXT NOT NULL, sic INTEGER, fiscal_year_end TEXT,
    template TEXT NOT NULL, PRIMARY KEY (cik, ingest_seq)
);
CREATE TABLE IF NOT EXISTS fin_filings (
    accession TEXT PRIMARY KEY, cik INTEGER NOT NULL, form TEXT NOT NULL, period_end TEXT NOT NULL,
    filed_on TEXT NOT NULL, accepted_at TEXT NOT NULL, available_at TEXT NOT NULL, availability_rule TEXT NOT NULL,
    items TEXT NOT NULL DEFAULT '[]', primary_document TEXT NOT NULL DEFAULT '',
    ingest_seq INTEGER NOT NULL REFERENCES fin_ingests
);
CREATE INDEX IF NOT EXISTS fin_filings_by_issuer ON fin_filings (cik, available_at);
CREATE TABLE IF NOT EXISTS fin_facts (
    fact_id TEXT PRIMARY KEY, cik INTEGER NOT NULL, accession TEXT NOT NULL REFERENCES fin_filings,
    tag TEXT NOT NULL, unit TEXT NOT NULL, start_on TEXT NOT NULL DEFAULT '', end_on TEXT NOT NULL,
    value TEXT NOT NULL, ingest_seq INTEGER NOT NULL REFERENCES fin_ingests,
    UNIQUE (accession, tag, unit, start_on, end_on, value)
);
CREATE INDEX IF NOT EXISTS fin_facts_by_issuer ON fin_facts (cik, tag, end_on);
CREATE TABLE IF NOT EXISTS fin_passages (
    passage_id TEXT PRIMARY KEY, cik INTEGER NOT NULL, accession TEXT NOT NULL REFERENCES fin_filings,
    section TEXT NOT NULL CHECK (section='mda'), ordinal INTEGER NOT NULL, headings TEXT NOT NULL,
    text TEXT NOT NULL, text_sha256 TEXT NOT NULL, extractor_version TEXT NOT NULL,
    ingest_seq INTEGER NOT NULL REFERENCES fin_ingests
);
CREATE INDEX IF NOT EXISTS fin_passages_by_issuer ON fin_passages (cik, accession);
CREATE TABLE IF NOT EXISTS fin_findings (
    finding_id TEXT PRIMARY KEY, cik INTEGER NOT NULL, code TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('block','warn','info')), accession TEXT NOT NULL DEFAULT '',
    detail TEXT NOT NULL, ingest_seq INTEGER NOT NULL REFERENCES fin_ingests
);
"""
_TABLES = ("schema", "ingests", "objects", "entities", "filings", "facts", "passages", "findings")
_FACTS = """SELECT f.fact_id,f.cik,f.accession,f.tag,f.unit,NULLIF(f.start_on,'') AS start,
    f.end_on AS end,f.value,g.form,g.filed_on,g.available_at FROM fin_facts f JOIN fin_filings g USING(accession) """
_LAST = datetime.max.replace(tzinfo=UTC)


class SourceObject(Record):
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    url: str
    retrieved_at: datetime
    bytes: int


class IngestBatch(Record):
    kind: Literal["bundle", "facts", "disclosures"] = "facts"
    cik: int | None = None
    input_sha256: str = ""
    entities: list[Entity] = Field(default_factory=list)
    filings: list[FilingRef] = Field(default_factory=list)
    facts: list[RawFact] = Field(default_factory=list)
    passages: list[PassageRow] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    objects: list[SourceObject] = Field(default_factory=list)
    concepts: ConceptMap | None = None
    unmapped_tags: list[str] = Field(default_factory=list)


class IngestResult(Record):
    ingest_seq: int
    status: Literal["complete", "partial"]
    filings: int
    facts_new: int
    facts_unchanged: int
    orphans: int
    findings: dict[str, int]
    passages: int
    unmapped_tags: list[str]


def _marks(items: Collection[str]) -> str:
    return ",".join("?" for _ in items)


def _fact_rows(cursor: sqlite3.Cursor) -> list[FactRow]:
    return [FactRow.model_validate(dict(row)) for row in cursor]


class FinancialStore:
    def __init__(self, path: Path | str = ":memory:"):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = RLock()
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA busy_timeout = 5000")
        self._db.execute("PRAGMA foreign_keys = ON")
        if self._db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='fin_schema'").fetchone():
            version = self._db.execute("SELECT COALESCE(MAX(version),0) FROM fin_schema").fetchone()[0]
            if version > 1:
                self._db.close()
                raise ValueError(f"Financial schema {version} is newer than supported. Please upgrade QFin Agent.")
        with self._db:
            self._db.executescript(_SCHEMA)
            for table in _TABLES:
                for verb in ("UPDATE", "DELETE"):
                    self._db.execute(f"""CREATE TRIGGER IF NOT EXISTS fin_{table}_no_{verb}
                        BEFORE {verb} ON fin_{table} BEGIN SELECT RAISE(ABORT,'evidence is append-only'); END;""")
            if self._db.execute("SELECT 1 FROM fin_schema WHERE version=1").fetchone() is None:
                self._db.execute("INSERT OR IGNORE INTO fin_schema VALUES(1,?)", (_utc(datetime.now(UTC)),))

    def close(self) -> None:
        self._db.close()

    def watermark(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COALESCE(MAX(ingest_seq),0) FROM fin_ingests").fetchone()[0])

    def _limit(self, watermark: int | None) -> int:
        return self.watermark() if watermark is None else watermark

    def has_snapshot(self, sha256: str) -> bool:
        with self._lock:
            return (
                self._db.execute(
                    "SELECT 1 FROM fin_ingests WHERE kind='bundle' AND input_sha256=?", (sha256,)
                ).fetchone()
                is not None
            )

    def entities(self, as_of: datetime | None = None, watermark: int | None = None) -> list[Entity]:
        with self._lock:
            rows = self._db.execute(
                """SELECT cik,issuer_id,name,tickers,former_names,sic,fiscal_year_end,template
                FROM fin_entities e JOIN
                (SELECT cik,MAX(ingest_seq) AS ingest_seq FROM fin_entities WHERE ingest_seq<=? GROUP BY cik)
                USING(cik,ingest_seq) WHERE ? IS NULL OR EXISTS
                (SELECT 1 FROM fin_filings g WHERE g.cik=e.cik AND g.available_at<=? AND g.ingest_seq<=?)
                ORDER BY issuer_id""",
                (self._limit(watermark), _utc(as_of), _utc(as_of), self._limit(watermark)),
            )
            return [
                Entity(
                    cik=r[0],
                    issuer_id=r[1],
                    name=r[2],
                    tickers=json.loads(r[3]),
                    aliases=json.loads(r[4]),
                    sic=r[5],
                    fiscal_year_end=r[6],
                    template=r[7],
                )
                for r in rows
            ]

    def filings(self, cik: int, as_of: datetime, watermark: int | None = None) -> list[FilingRef]:
        with self._lock:
            rows = self._db.execute(
                """SELECT accession,cik,form,period_end,filed_on,accepted_at,available_at,
                availability_rule,items,primary_document FROM fin_filings WHERE cik=? AND available_at<=?
                AND ingest_seq<=? ORDER BY available_at,accession""",
                (cik, _utc(as_of), self._limit(watermark)),
            )
            return [FilingRef.model_validate(dict(r) | {"items": json.loads(r["items"])}) for r in rows]

    def panel_rows(
        self, cik: int, tags: frozenset[str], as_of: datetime, watermark: int | None = None
    ) -> list[FactRow]:
        limit = self._limit(watermark)
        with self._lock:
            return _fact_rows(
                self._db.execute(
                    _FACTS
                    + f"""WHERE f.cik=? AND g.available_at<=?
                AND f.ingest_seq<=? AND g.ingest_seq<=? AND f.tag IN ({_marks(tags)})
                ORDER BY f.end_on,g.available_at,f.accession,f.tag,f.fact_id""",
                    (cik, _utc(as_of), limit, limit, *tags),
                )
            )

    def facts_by_id(self, ids: Collection[str]) -> dict[str, FactRow]:
        with self._lock:
            return {
                r.fact_id: r
                for r in _fact_rows(self._db.execute(_FACTS + f"WHERE fact_id IN ({_marks(ids)})", tuple(ids)))
            }

    def passages(
        self, cik: int, accessions: Sequence[str], as_of: datetime, watermark: int | None = None
    ) -> list[PassageRow]:
        limit = self._limit(watermark)
        with self._lock:
            rows = self._db.execute(
                f"""SELECT passage_id,accession,section,ordinal,headings,text,text_sha256,
                extractor_version FROM fin_passages p JOIN fin_filings g USING(accession)
                WHERE p.cik=? AND g.available_at<=? AND p.ingest_seq<=? AND g.ingest_seq<=?
                AND accession IN ({_marks(accessions)}) ORDER BY accession,ordinal,passage_id""",  # noqa: S608
                (cik, _utc(as_of), limit, limit, *accessions),
            )
            return [PassageRow.model_validate(dict(r) | {"headings": json.loads(r["headings"])}) for r in rows]

    def findings(self, cik: int) -> list[Finding]:
        with self._lock:
            return [
                Finding.model_validate(dict(r))
                for r in self._db.execute(
                    "SELECT cik,code,severity,accession,detail FROM fin_findings WHERE cik=? ORDER BY rowid", (cik,)
                )
            ]

    def unmapped_tags(self, cik: int) -> list[str]:
        with self._lock:
            row = self._db.execute(
                "SELECT counts FROM fin_ingests WHERE cik=? AND kind='facts' ORDER BY ingest_seq DESC LIMIT 1", (cik,)
            ).fetchone()
            return json.loads(row[0])["unmapped_tags"] if row else []

    def ingest(self, batch: IngestBatch) -> IngestResult:
        """Reserve the writer before reading existing keys. Insert the final counts before evidence."""
        started = _utc(datetime.now(UTC))
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            checksum = batch.input_sha256 or digest(batch)
            if batch.kind == "bundle":
                old = self._db.execute(
                    "SELECT counts FROM fin_ingests WHERE kind='bundle' AND input_sha256=?", (checksum,)
                ).fetchone()
                if old:
                    return IngestResult.model_validate_json(old[0])
            filings, facts, findings = self._prepare(batch)
            result = IngestResult(
                ingest_seq=self.watermark() + 1,
                status="partial" if any(f.severity != "info" for f in findings) else "complete",
                filings=len(batch.filings),
                facts_new=len(facts),
                facts_unchanged=len(batch.facts) - len(facts),
                orphans=sum(f.code == "orphan_accession" for f in findings),
                findings=dict(Counter(f.severity for f in findings)),
                passages=len(batch.passages),
                unmapped_tags=batch.unmapped_tags,
            )
            seq = result.ingest_seq
            self._db.execute(
                "INSERT INTO fin_ingests VALUES(?,?,?,?,?,?,?,?)",
                (
                    seq,
                    batch.kind,
                    batch.cik,
                    result.status,
                    started,
                    _utc(datetime.now(UTC)),
                    checksum,
                    result.model_dump_json(),
                ),
            )
            self._insert(batch, filings, facts, findings, seq)
            return result

    def _prepare(self, batch: IngestBatch) -> tuple[dict[str, FilingRef], list[RawFact], list[Finding]]:
        concepts = batch.concepts or load_concepts()
        ciks = {x.cik for x in batch.entities} | {f.cik for f in batch.filings}
        ciks.update(x.cik for x in batch.facts)
        ciks.update(x.cik for x in batch.findings)
        if batch.cik is not None:
            ciks.add(batch.cik)
        if batch.kind != "bundle" and len(ciks) != 1:
            raise EvidenceConflict("Expected a single issuer.")
        filings = {f.accession: f for cik in ciks for f in self.filings(cik, _LAST)}
        for ref in batch.filings:
            owner = self._db.execute("SELECT cik FROM fin_filings WHERE accession=?", (ref.accession,)).fetchone()
            if owner and owner[0] != ref.cik:
                raise EvidenceConflict("Accession already belongs to another issuer.")
            if filings.setdefault(ref.accession, ref) != ref:
                raise EvidenceConflict("Filing header changed.")
        tags = concepts.tags() | frozenset(r.tag for r in batch.facts)
        rows = {cik: self.panel_rows(cik, tags, _LAST) for cik in ciks}
        existing = {(r.accession, r.tag, r.unit, r.start, r.end, r.value) for group in rows.values() for r in group}
        keys = {key[:-1] for key in existing}
        findings = list(batch.findings)
        facts = []
        for row in batch.facts:
            filing = filings.get(row.accession)
            if not filing or filing.cik != row.cik:
                raise EvidenceConflict("Fact has no matching issuer and accession.")
            key = row.accession, row.tag, row.unit, row.start, row.end, row.value
            if row.fact_id != fact_id(*key):
                raise EvidenceConflict("Fact identifier mismatch.")
            if key in existing:
                continue
            if key[:-1] in keys:
                findings.append(
                    Finding(
                        cik=row.cik,
                        code="source_value_changed",
                        severity="warn",
                        accession=row.accession,
                        detail=f"{row.tag} {row.start} to {row.end} new value {row.value}.",
                    )
                )
            existing.add(key)
            facts.append(row)
            rows[row.cik].append(
                FactRow(
                    **row.model_dump(), form=filing.form, filed_on=filing.filed_on, available_at=filing.available_at
                )
            )
        if batch.kind != "disclosures":
            for cik in sorted(ciks):
                findings.extend(quality_checks(rows[cik], [f for f in filings.values() if f.cik == cik], concepts))
        return filings, facts, findings

    def _insert(
        self, batch: IngestBatch, filings: dict[str, FilingRef], facts: list[RawFact], findings: list[Finding], seq: int
    ) -> None:
        db = self._db
        db.executemany(
            "INSERT INTO fin_objects VALUES(?,?,?,?,?) ON CONFLICT(sha256) DO NOTHING",
            [(o.sha256, o.url, _utc(o.retrieved_at), o.bytes, seq) for o in batch.objects],
        )
        db.executemany(
            "INSERT INTO fin_entities VALUES(?,?,?,?,?,?,?,?,?)",
            [
                (
                    e.cik,
                    seq,
                    e.issuer_id,
                    e.name,
                    canonical(e.tickers),
                    canonical(e.aliases),
                    e.sic,
                    e.fiscal_year_end,
                    e.template,
                )
                for e in batch.entities
            ],
        )
        db.executemany(
            "INSERT INTO fin_filings VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(accession) DO NOTHING",
            [
                (
                    f.accession,
                    f.cik,
                    f.form,
                    f.period_end.isoformat(),
                    f.filed_on.isoformat(),
                    _utc(f.accepted_at),
                    _utc(f.available_at),
                    f.availability_rule,
                    canonical(f.items),
                    f.primary_document,
                    seq,
                )
                for f in batch.filings
            ],
        )
        db.executemany(
            "INSERT INTO fin_facts VALUES(?,?,?,?,?,?,?,?,?)",
            [
                (r.fact_id, r.cik, r.accession, r.tag, r.unit, str(r.start or ""), str(r.end), str(r.value), seq)
                for r in facts
            ],
        )
        for p in batch.passages:
            if p.accession not in filings:
                raise EvidenceConflict("Unknown passage accession.")
            data = (
                p.passage_id,
                filings[p.accession].cik,
                p.accession,
                p.section,
                p.ordinal,
                canonical(p.headings),
                p.text,
                p.text_sha256,
                p.extractor_version,
            )
            old = db.execute("SELECT * FROM fin_passages WHERE passage_id=?", (p.passage_id,)).fetchone()
            if old is None:
                db.execute("INSERT INTO fin_passages VALUES(?,?,?,?,?,?,?,?,?,?)", (*data, seq))
            elif tuple(old)[:-1] != data:
                raise EvidenceConflict("Passage content changed.")
        db.executemany(
            "INSERT INTO fin_findings VALUES(?,?,?,?,?,?,?) ON CONFLICT(finding_id) DO NOTHING",
            [(digest(f), f.cik, f.code, f.severity, f.accession, f.detail, seq) for f in findings],
        )
