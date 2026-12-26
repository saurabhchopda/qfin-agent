"""Load evidence shipped with the package. None of it is parsed from a live filing at run time."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping
from datetime import UTC, date, datetime, time
from decimal import Decimal, InvalidOperation
from importlib.resources import files
from typing import Any, get_args
from zoneinfo import ZoneInfo

from qfin_agent.evidence.models import Concept, DocumentVersion, Fact, Issuer
from qfin_agent.evidence.store import EvidenceStore
from qfin_agent.models.schemas import OHLCVBar

BUNDLE = files("qfin_agent") / "bundled"
CONCEPTS: tuple[Concept, ...] = get_args(Concept)
REQUIRED = {"scope", "currency", "scale", "months", "period_end"}
PRICE_RELEASE = time(16, 15, tzinfo=ZoneInfo("America/New_York"))


def parse_statement(text: str, *, doc_id: str, issuer: str) -> list[Fact]:
    """Read normalized rows by header name. A blank cell means not reported, never zero."""
    reader = csv.DictReader(io.StringIO(text))
    headers = set(reader.fieldnames or [])
    if missing := REQUIRED - headers:
        raise ValueError(f"statement is missing columns: {', '.join(sorted(missing))}")
    facts: dict[str, Fact] = {}
    for row in reader:
        for concept in CONCEPTS:
            cell = (row.get(concept) or "").strip()
            if not cell:
                continue
            try:
                value = Decimal(cell)
            except InvalidOperation as exc:
                raise ValueError(f"{concept} has a non-numeric value: {cell!r}") from exc
            months, end = int(row["months"]), date.fromisoformat(row["period_end"])
            fact_id = f"{doc_id}:{concept}:{row['scope']}:{months}m:{end}"
            if fact_id in facts:
                raise ValueError(f"duplicate cell {fact_id}")
            facts[fact_id] = Fact(
                fact_id=fact_id,
                doc_id=doc_id,
                issuer=issuer,
                concept=concept,
                scope=row["scope"],
                months=months,
                period_end=end,
                value=value,
                currency=row["currency"],
                scale=int(row["scale"]),
                locator=f"Statement of operations, {concept.replace('_', ' ')}, {months} months ended {end}",
            )
    return list(facts.values())


def build_document(meta: Mapping[str, Any], statement: str) -> DocumentVersion:
    """Combine document metadata, passages and a normalized statement."""
    fields = {k: v for k, v in meta.items() if k not in ("statement", "passages")}
    doc_id, issuer = meta["doc_id"], meta["issuer"]
    passages = [
        {
            "passage_id": f"{doc_id}#p{number}",
            "doc_id": doc_id,
            "issuer": issuer,
            "text": item["text"],
            "title": meta["title"] + (f", page {item['page']}" if item.get("page") else ""),
            "source": (meta.get("source_urls") or [""])[-1],
            "section": item["section"],
            "scope": item["scope"],
            "period_end": meta["period_end"],
        }
        for number, item in enumerate(meta["passages"], start=1)
    ]
    facts = parse_statement(statement, doc_id=doc_id, issuer=issuer)
    return DocumentVersion.model_validate({**fields, "facts": facts, "passages": passages})


def bundled_documents() -> list[DocumentVersion]:
    folder = BUNDLE / "documents"
    metas = [json.loads(f.read_text("utf-8")) for f in folder.iterdir() if f.name.endswith(".json")]
    documents = [build_document(m, (folder / m["statement"]).read_text("utf-8")) for m in metas]
    return sorted(documents, key=lambda d: d.doc_id)


def bundled_issuers() -> list[Issuer]:
    return [Issuer(**item) for item in json.loads((BUNDLE / "issuers.json").read_text("utf-8"))]


def bundled_bars(name: str) -> list[tuple[OHLCVBar, datetime, datetime]]:
    """Return fictional bars, each usable from 16:15 New York time on its own session."""
    rows = csv.DictReader(io.StringIO((BUNDLE / "prices" / f"{name}.csv").read_text("utf-8")))
    out = []
    for row in rows:
        day = date.fromisoformat(row["session"])
        released = datetime.combine(day, PRICE_RELEASE).astimezone(UTC)
        values = {k: float(row[k]) for k in ("open", "high", "low", "close", "volume")}
        bar = OHLCVBar(timestamp=datetime(day.year, day.month, day.day, tzinfo=UTC), **values)
        out.append((bar, released, released))
    return out


def load_bundle(store: EvidenceStore) -> EvidenceStore:
    """Insert every bundled record, or none if any fails. Safe to repeat."""
    with store.transaction():
        for issuer in bundled_issuers():
            store.add_issuer(issuer)
        for document in bundled_documents():
            store.add_document(document)
        store.add_bars("LARKFIELD", bundled_bars("larkfield"))
    return store
