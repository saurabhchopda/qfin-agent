"""Compare actual panels before and after inserting later SEC filings."""

import random
from datetime import UTC, datetime, timedelta

from qfin_agent.financials.bundle import load_snapshot
from qfin_agent.financials.contracts import Gap, RawFact
from qfin_agent.financials.panel import FinancialPanel
from qfin_agent.financials.registry import load_concepts
from qfin_agent.financials.store import FinancialStore, IngestBatch
from qfin_agent.runs import digest


def test_random_public_cutoffs_are_stable_when_later_filings_arrive():
    rng = random.Random(149)  # noqa: S311 - deterministic test sample
    concepts = load_concepts()
    source = FinancialStore()
    load_snapshot(source)
    store = FinancialStore()
    split = datetime(2025, 1, 1, tzinfo=UTC)
    start = datetime(2018, 3, 1, tzinfo=UTC)
    for entity in source.entities():
        rows = source.panel_rows(entity.cik, concepts.tags(), split)
        facts = [RawFact.model_validate(r.model_dump(include=set(RawFact.model_fields))) for r in rows]
        store.ingest(IngestBatch(entities=[entity], filings=source.filings(entity.cik, split), facts=facts))
    cases = [
        (rng.choice(store.entities()), start + timedelta(seconds=rng.randrange((split - start).days * 86400)))
        for _ in range(200)
    ]

    def signature(entity, cutoff):
        p = FinancialPanel.load(store, entity, cutoff, concepts)
        assert all(r.available_at <= cutoff for r in p.rows)
        assert all(f.available_at <= cutoff for f in p.filings)
        ends = p.quarter_ends()
        used = []
        if ends:
            for key, spec in concepts.concepts.items():
                q = p.instant(key, ends[-1]) if spec.kind == "instant" else p.trailing(key, ends[-1])
                if not isinstance(q, Gap):
                    assert all(f.available_at <= cutoff for f in q.facts)
                    used.append((key, q.value, [f.fact_id for f in q.facts]))
        return digest([[r.fact_id for r in p.rows], p.filings, p.findings, list(map(str, ends)), used])

    before = [signature(*case) for case in cases]
    load_snapshot(store)
    assert before == [signature(*case) for case in cases]
    store.close()
    source.close()
