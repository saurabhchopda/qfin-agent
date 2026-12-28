"""Acquire one issuer or replay its saved responses without a network client."""

import gzip
import os
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import structlog
from pydantic import TypeAdapter

from qfin_agent.financials.edgar import SINCE, filing_index, parse_companyfacts
from qfin_agent.financials.registry import ConceptMap
from qfin_agent.financials.store import FinancialStore, IngestBatch, IngestResult, SourceObject
from qfin_agent.runs import _write_atomic, canonical, digest
from qfin_agent.sec import DATA_HOST, Fetched, SecClient, SecError

log = structlog.get_logger(__name__)


def source_object(response: Fetched) -> SourceObject:
    body = response.body.encode()
    if sha256(body).hexdigest() != response.sha256:
        raise SecError("SEC source checksum mismatch.")
    return SourceObject(sha256=response.sha256, bytes=len(body), url=response.url, retrieved_at=response.retrieved_at)


def save_raw(raw: Path, response: Fetched) -> SourceObject:
    obj = source_object(response)
    path = raw / obj.sha256[:2] / f"{obj.sha256}.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(gzip.compress(response.body.encode(), mtime=0))
    os.replace(temp.name, path)
    return obj


class RawClient(SecClient):
    """The most recently completed issuer capture, addressed by URL and verified by hash."""

    def __init__(self, raw: Path, cik: int):
        objects = TypeAdapter(list[SourceObject]).validate_json((raw / f"CIK{cik:010d}.json").read_bytes())
        self.files = {obj.url: (obj, raw / obj.sha256[:2] / f"{obj.sha256}.gz") for obj in objects}

    def get(self, path: str, *, max_age: timedelta = timedelta(0)) -> Fetched:  # noqa: ARG002
        if DATA_HOST + path not in self.files:
            raise SecError("Missing saved SEC response.")
        obj, filename = self.files[DATA_HOST + path]
        with gzip.open(filename) as stream:
            body = stream.read(obj.bytes + 1)
        if len(body) != obj.bytes or sha256(body).hexdigest() != obj.sha256:
            raise SecError("Saved response checksum mismatch.")
        return Fetched(
            url=obj.url, sha256=obj.sha256, retrieved_at=obj.retrieved_at, body=body.decode(), from_cache=True
        )


def company_batch(
    client: SecClient, cik: int, concepts: ConceptMap, since: date = SINCE
) -> tuple[IngestBatch, list[Fetched]]:
    entity, filings, sources = filing_index(client, cik, since)
    data = client.get(f"/api/xbrl/companyfacts/CIK{cik:010d}.json")
    sources.append(data)
    objects = [source_object(item) for item in sources]
    parsed = parse_companyfacts(data.body, cik, {f.accession: f for f in filings}, concepts.tags(), since)
    batch = IngestBatch(
        cik=cik,
        entities=[entity],
        filings=filings,
        facts=parsed.facts,
        findings=parsed.findings,
        unmapped_tags=parsed.unmapped_tags,
        objects=objects,
        concepts=concepts,
        input_sha256=digest([str(since), concepts.sha256, *[o.sha256 for o in objects]]),
    )
    return batch, sources


def ingest_company(
    client: SecClient, store: FinancialStore, raw: Path, cik: int, concepts: ConceptMap, since: date = SINCE
) -> IngestResult:
    log.info("ingest_start", cik=cik)
    try:
        batch, sources = company_batch(client, cik, concepts, since)
        if not isinstance(client, RawClient):
            for source in sources:
                save_raw(raw, source)
            _write_atomic(raw / f"CIK{cik:010d}.json", canonical(batch.objects))
        result = store.ingest(batch)
    except Exception as exc:
        log.error("ingest_failed", cik=cik, error_type=type(exc).__name__)
        raise
    log.info("ingest_end", cik=cik, **result.model_dump(exclude={"unmapped_tags"}))
    return result
