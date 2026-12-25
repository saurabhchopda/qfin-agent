"""Case B: delayed evidence, a correction, and exact replay. All times are New York, 2025-07-30."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D
from zoneinfo import ZoneInfo

import pytest

from qfin_agent.evidence import EvidenceStore
from qfin_agent.evidence.bundle import bundled_documents, bundled_issuers, load_bundle
from qfin_agent.evidence.store import EvidenceConflict
from qfin_agent.runs import AnalysisRequest, digest
from qfin_agent.service import AnalystService

QUESTION = "Did Larkfield's operating margin improve in Q2 2025?"
NY = ZoneInfo("America/New_York")


def at(clock: str) -> str:
    hour, minute = map(int, clock.split(":")[:2])
    return datetime(2025, 7, 30, hour, minute, tzinfo=NY).isoformat()


def doc(doc_id: str):
    return next(d for d in bundled_documents() if d.doc_id == doc_id)


FUTURE_MARKERS = ("2025Q2", "250", "22.5", "20:05", "20:07", "20:20", "20:22", "L2 sensor", "Amendment")


@pytest.mark.parametrize("clock", ["16:00", "16:06"])
def test_abstains_and_leaks_nothing_before_first_use(ask, clock: str) -> None:
    run = ask(QUESTION, at(clock))
    assert (run.answer.status, run.answer.code) == ("abstain", "period_not_available")
    body = run.model_dump_json()
    assert not [m for m in FUTURE_MARKERS if m in body]


@pytest.mark.parametrize("clock", ["16:07", "16:08", "16:21"])
def test_uses_the_original_report(ask, clock: str) -> None:
    run = ask(QUESTION, at(clock))
    c = run.comparison
    assert (c.prior_ratio, c.current_ratio, c.change_bps) == (D("0.12"), D("0.1"), D(-200))
    assert {o.doc_id for o in c.operands} == {"LARKFIELD-2025Q2-v1", "LARKFIELD-2024Q2-v1"}
    body = run.model_dump_json()
    assert not [m for m in ("22.5", "20:20", "20:22", "Amendment", "warranty", "-v2") if m in body]


def test_uses_the_amendment_for_the_cell_it_restates(ask) -> None:
    c = ask(QUESTION, at("16:22")).comparison
    assert (c.prior_ratio, c.current_ratio, c.change_bps) == (D("0.12"), D("0.09"), D(-300))
    sources = {o.role: o.doc_id for o in c.operands}
    assert sources["current_numerator"] == "LARKFIELD-2025Q2-v2"
    assert sources["current_net_sales"] == "LARKFIELD-2025Q2-v1"  # The amendment did not restate sales.


def test_rerun_after_the_amendment_recovers_the_original(ask) -> None:
    first = ask(QUESTION, at("16:08"))
    amended = ask(QUESTION, at("16:22"))  # Warms every cache with later evidence.
    again = ask(QUESTION, at("16:08"))
    assert again == first
    assert digest(again) == digest(first)
    assert again.run_id == first.run_id != amended.run_id
    assert "warranty" in amended.model_dump_json()


def test_time_zone_spelling_does_not_matter(ask) -> None:
    assert ask(QUESTION, "2025-07-30T16:07:00-04:00") == ask(QUESTION, "2025-07-30T20:07:00Z")
    assert ask(QUESTION, "2025-07-31T01:37:00+05:30") == ask(QUESTION, "2025-07-30T20:07:00Z")
    assert ask(QUESTION, "2025-07-30T20:06:59.999999Z").answer.status == "abstain"
    with pytest.raises(ValueError, match="timezone"):
        AnalysisRequest(question=QUESTION, as_of="2025-07-30T16:07:00")


def test_inserting_future_documents_changes_nothing(ask, store) -> None:
    before = ask(QUESTION, at("16:08"))
    late = doc("LARKFIELD-2025Q2-v2")
    moment = datetime(2025, 7, 30, 21, tzinfo=UTC)
    for i in range(20):
        passages = [p.model_copy(update={"doc_id": f"F{i}", "passage_id": f"F{i}#p1"}) for p in late.passages]
        store.add_document(
            late.model_copy(
                update={
                    "doc_id": f"F{i}", "family_id": f"F{i}", "revision": 1, "corrects": None, "facts": [],
                    "passages": passages, "published_at": moment, "available_at": moment + timedelta(minutes=i),
                }
            )
        )  # fmt: skip
    assert ask(QUESTION, at("16:08")) == before
    fresh = load_bundle(EvidenceStore())
    import asyncio

    request = AnalysisRequest(question=QUESTION, as_of=at("16:08"))
    assert asyncio.run(AnalystService(fresh).analyze(request))[0] == before


def test_unknown_times_are_never_eligible(store) -> None:
    template = doc("LARKFIELD-2025Q2-v1")
    for i, update in enumerate(({"published_at": None}, {"available_at": None})):
        store.add_document(
            template.model_copy(update={"doc_id": f"U{i}", "family_id": f"U{i}", "facts": [], "passages": [], **update})
        )
    issuer = next(i for i in store.issuers() if i.issuer_id == "LARKFIELD")
    view = store.view(issuer, datetime(2030, 1, 1, tzinfo=UTC))
    assert not {"U0", "U1"} & {d.doc_id for d in view.documents}


def test_late_arrival_counts_from_first_use(store) -> None:
    template = doc("LARKFIELD-2024Q2-v1")
    late = template.model_copy(
        update={"doc_id": "L", "family_id": "L", "facts": [], "passages": [],
                "available_at": datetime(2025, 7, 30, 20, 30, tzinfo=UTC)}
    )  # fmt: skip
    store.add_document(late)
    issuer = next(i for i in store.issuers() if i.issuer_id == "LARKFIELD")
    seen = [
        "L" in {d.doc_id for d in store.view(issuer, datetime(2025, 7, 30, 20, m, tzinfo=UTC)).documents}
        for m in (29, 30)
    ]
    assert seen == [False, True]


def test_store_is_append_only_and_duplicate_events_are_harmless(store, ask) -> None:
    before = ask(QUESTION, at("16:08"))
    original = doc("LARKFIELD-2025Q2-v1")
    assert store.add_document(original) is False
    assert ask(QUESTION, at("16:08")) == before
    with pytest.raises(EvidenceConflict):
        store.add_document(original.model_copy(update={"title": "changed"}))
    for statement in ("DELETE FROM documents", "UPDATE documents SET revision = 9"):
        with pytest.raises(Exception, match="append-only"):
            store._db.execute(statement)


def test_market_snapshot_is_the_same_all_afternoon(store) -> None:
    def bars(clock: str):
        return store.bars("LARKFIELD", datetime.fromisoformat(at(clock)))

    assert bars("16:00") == bars("16:22")
    assert str(bars("16:22")[-1].timestamp.date()) == "2025-07-29"


def test_reconstructed_and_fictional_times_are_labelled(ask) -> None:
    card = ask("Did Apple's operating margin improve in Q3 2023?", "2023-08-04T14:00:00Z").evidence[0]
    assert card.availability_basis == "reconstructed_public"
    assert "No system observed the arrival" in card.availability_note
    assert json.loads(card.model_dump_json())["extraction"] == "bundled_normalized"
    assert ask(QUESTION, at("16:08")).evidence[0].availability_basis == "fictional"


def test_an_interrupted_load_leaves_nothing_behind() -> None:
    store = EvidenceStore()

    def load() -> None:
        with store.transaction():
            for issuer in bundled_issuers():
                store.add_issuer(issuer)
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        load()
    assert store.issuers() == []
    assert len(load_bundle(store).issuers()) == 2
