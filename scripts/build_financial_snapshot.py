"""Build or byte-check the offline snapshot from an SEC response manifest."""

import argparse
import gzip
import json
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from qfin_agent.config import get_settings
from qfin_agent.financials.contracts import RawFact
from qfin_agent.financials.edgar import PERIODIC, SINCE, TRANSITION, DataClient
from qfin_agent.financials.ingest import RawClient, company_batch
from qfin_agent.financials.registry import load_concepts
from qfin_agent.financials.store import SourceObject
from qfin_agent.runs import canonical
from qfin_agent.sec import SecClient

ROOT = Path(__file__).resolve().parents[1] / "src/qfin_agent/bundled/financials"
CIKS = (320193, 789019, 1652044, 1018724, 1326801, 1045810, 104169, 909832)


class SavedResponses(RawClient):
    def __init__(self, source: Path):
        self.files = {}
        for entry in json.loads((source / "MANIFEST.json").read_bytes()):
            obj = SourceObject(
                sha256=entry["sha256_uncompressed"],
                url=entry["url"],
                bytes=entry["bytes"],
                retrieved_at=entry["retrieved_at"],
            )
            if Path(entry["file"]).name != entry["file"]:
                raise ValueError("Invalid source filename.")
            self.files[obj.url] = obj, source / entry["file"]


def build(client: SecClient) -> dict[str, bytes]:
    concepts = load_concepts()
    entities = []
    filings = []
    facts = []
    objects = []
    expected = set()
    for cik in CIKS:
        batch, sources = company_batch(client, cik, concepts)
        if batch.findings:
            raise ValueError(f"{cik}: {len(batch.findings)} orphan facts")
        entities.extend(batch.entities)
        filings.extend(batch.filings)
        facts.extend(batch.facts)
        objects.extend(batch.objects)
        gaap = json.loads(sources[-1].body, parse_float=Decimal)["facts"]["us-gaap"]
        for tag in gaap.keys() & concepts.tags():
            for item in gaap[tag]["units"].get("USD", []):
                if item["form"] in PERIODIC | TRANSITION and item["end"] >= str(SINCE):
                    expected.add((cik, item["accn"], tag, "USD", item.get("start", ""), item["end"], item["val"]))
    lines = "".join(
        canonical(f) + "\n" for f in sorted(facts, key=lambda f: (f.cik, f.tag, f.end, f.accession, f.fact_id))
    )
    # Python 3.12 delegates the OS byte to zlib. Pin it to "unknown" on every platform.
    compressed = gzip.compress(lines.encode(), mtime=0)
    files = {
        "entities.json": canonical(sorted(entities, key=lambda e: e.cik)).encode(),
        "filings.json": canonical(sorted(filings, key=lambda f: (f.cik, f.accession))).encode(),
        "facts.jsonl.gz": compressed[:9] + b"\xff" + compressed[10:],
    }
    actual = set()
    for line in gzip.decompress(files["facts.jsonl.gz"]).splitlines():
        row = RawFact.model_validate_json(line)
        actual.add((row.cik, row.accession, row.tag, row.unit, str(row.start or ""), str(row.end), row.value))
    if actual != expected or len(actual) != len(facts):
        raise ValueError(f"{len(actual ^ expected)} mismatches or duplicate facts.")
    meta = {
        "attribution": "Source: U.S. Securities and Exchange Commission (SEC), EDGAR companyfacts and submissions.",
        "since": str(SINCE),
        "concepts_sha256": concepts.sha256,
        "sources": sorted(objects, key=lambda o: o.url),
        "files": {name: sha256(body).hexdigest() for name, body in files.items()},
    }
    files["manifest.json"] = (canonical(meta) + "\n").encode()
    size = sum(map(len, files.values()))
    if size > 500_000:
        raise ValueError(f"Snapshot too large: {size} bytes.")
    print(
        f"{len(actual)} facts, 0 orphans, 0 mismatches, {size} bytes, "
        f"manifest {sha256(files['manifest.json']).hexdigest()}"
    )
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    client = (
        SavedResponses(args.source)
        if args.source
        else DataClient(get_settings().sec_user_agent, Path("qfin-output/sec"))
    )
    files = build(client)
    if args.check:
        if any(not (ROOT / name).is_file() or (ROOT / name).read_bytes() != body for name, body in files.items()):
            print("Snapshot differs.")
            return 1
        print("Snapshot unchanged.")
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        for name, body in files.items():
            (ROOT / name).write_bytes(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
