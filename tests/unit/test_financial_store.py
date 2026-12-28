import sqlite3
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from qfin_agent.evidence.bundle import load_bundle
from qfin_agent.evidence.store import EvidenceConflict, EvidenceStore
from qfin_agent.financials.bundle import load_snapshot
from qfin_agent.financials.contracts import FilingRef, PassageRow, RawFact, fact_id
from qfin_agent.financials.registry import load_concepts
from qfin_agent.financials.store import FinancialStore, IngestBatch

AT = datetime(2021, 4, 1, tzinfo=UTC)
END = date(2021, 3, 31)
REF = FilingRef(
    cik=1, accession="doc", form="10-Q", period_end=END, filed_on=AT.date(), accepted_at=AT, available_at=AT
)
TAGS = frozenset(["InventoryNet"])


def fact(value):
    return RawFact(
        cik=1,
        accession="doc",
        tag="InventoryNet",
        unit="USD",
        start=None,
        end=END,
        value=value,
        fact_id=fact_id("doc", "InventoryNet", "USD", None, END, Decimal(value)),
    )


def test_conflict_and_two_clocks(tmp_path):
    path = tmp_path / "evidence.sqlite"
    store = FinancialStore(path)
    first = store.ingest(IngestBatch(filings=[REF], facts=[fact(1), fact(1)]))
    assert first.facts_new == 1
    passage = PassageRow(passage_id="p", accession="doc", ordinal=1, headings=[], text="sample", text_sha256="checksum")
    second = store.ingest(IngestBatch(cik=1, facts=[fact(2)], passages=[passage]))
    assert second.status == "partial"
    assert {f.code for f in store.findings(1)} == {"value_conflict", "source_value_changed"}
    assert not store.panel_rows(1, TAGS, AT - timedelta(microseconds=1))
    assert not store.filings(1, AT, 0)
    assert len(store.panel_rows(1, TAGS, AT, 1)) == 1
    rows = store.panel_rows(1, TAGS, AT)
    assert {r.value for r in rows} == {1, 2}
    assert store.facts_by_id([r.fact_id for r in rows]) == {r.fact_id: r for r in rows}
    assert not store.passages(1, ["doc"], AT, 1)
    assert not store.passages(1, ["doc"], AT - timedelta(microseconds=1))
    assert store.passages(1, ["doc"], AT) == [passage]
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT DISTINCT start_on FROM fin_facts").fetchall() == [("",)]
        assert (
            len(db.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND name LIKE 'fin_%'").fetchall())
            == 16
        )
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("DELETE FROM fin_facts")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            db.execute("UPDATE fin_filings SET form='new'")


def test_mid_batch_rollback():
    store = FinancialStore()
    passage = PassageRow(passage_id="p", accession="unknown", ordinal=1, headings=[], text="one", text_sha256="hash")
    with pytest.raises(EvidenceConflict, match="passage"):
        store.ingest(IngestBatch(filings=[REF], facts=[fact(1)], passages=[passage]))
    assert store.watermark() == 0
    assert not store.filings(1, AT)
    assert not store.facts_by_id([fact(1).fact_id])


def test_legacy_workspace_and_snapshot(tmp_path):
    path = tmp_path / "evidence.sqlite"
    old = load_bundle(EvidenceStore(path))
    before = [old.view(e, AT) for e in old.issuers()]
    old.close()
    store = FinancialStore(path)
    load_snapshot(store)
    load_snapshot(store)
    assert store.watermark() == 1
    assert len(store.entities()) == 8
    assert not store.entities(datetime(2017, 1, 1, tzinfo=UTC))
    for issuer in store.entities():
        assert store.panel_rows(issuer.cik, load_concepts().tags(), AT)
        assert not [f for f in store.findings(issuer.cik) if f.severity == "block"]
    store.close()
    reopened = EvidenceStore(path)
    assert [reopened.view(e, AT) for e in reopened.issuers()] == before
    reopened.close()


def test_accession_cannot_switch_issuer():
    store = FinancialStore()
    store.ingest(IngestBatch(filings=[REF]))
    with pytest.raises(EvidenceConflict, match="issuer"):
        store.ingest(IngestBatch(filings=[REF.model_copy(update={"cik": 2})]))
    assert store.watermark() == 1


def test_newer_schema_requires_an_upgrade(tmp_path):
    path = tmp_path / "evidence.sqlite"
    FinancialStore(path).close()
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO fin_schema VALUES(2,'future')")
    with pytest.raises(ValueError, match="upgrade"):
        FinancialStore(path)
