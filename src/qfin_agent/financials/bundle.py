"""Read the checksummed, offline numeric snapshot shipped with this package."""

import gzip
import json
from hashlib import sha256

from pydantic import TypeAdapter

from qfin_agent.evidence.bundle import BUNDLE
from qfin_agent.financials.contracts import Entity, FilingRef, RawFact
from qfin_agent.financials.store import FinancialStore, IngestBatch, SourceObject

SNAPSHOT = BUNDLE / "financials"


def load_snapshot(store: FinancialStore) -> None:
    manifest = (SNAPSHOT / "manifest.json").read_bytes()
    checksum = sha256(manifest).hexdigest()
    if store.has_snapshot(checksum):
        return
    meta = json.loads(manifest)

    def read(name: str) -> bytes:
        data = (SNAPSHOT / name).read_bytes()
        if sha256(data).hexdigest() != meta["files"][name]:
            raise ValueError(f"Snapshot checksum mismatch: {name}")
        return data

    store.ingest(
        IngestBatch(
            kind="bundle",
            input_sha256=checksum,
            entities=TypeAdapter(list[Entity]).validate_json(read("entities.json")),
            filings=TypeAdapter(list[FilingRef]).validate_json(read("filings.json")),
            facts=[RawFact.model_validate_json(line) for line in gzip.decompress(read("facts.jsonl.gz")).splitlines()],
            objects=TypeAdapter(list[SourceObject]).validate_python(meta["sources"]),
        )
    )
