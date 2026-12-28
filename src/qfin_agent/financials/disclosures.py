"""Acquire only the latest eight periodic reports and keep raw HTML outside the evidence DB."""

import gzip
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path

from qfin_agent.financials.contracts import FilingRef, Finding
from qfin_agent.financials.edgar import ARCHIVE_HOST, ArchiveClient
from qfin_agent.financials.ingest import save_raw, source_object
from qfin_agent.financials.sections import ExtractionError, extract_mda, to_passages
from qfin_agent.financials.store import IngestBatch, SourceObject
from qfin_agent.runs import _write_atomic
from qfin_agent.sec import Fetched, SecError


def _report(client: ArchiveClient | None, raw: Path, filing: FilingRef, discard_html: bool) -> Fetched:
    path = f"/Archives/edgar/data/{filing.cik}/{filing.accession.replace('-', '')}/{filing.primary_document}"
    url = ARCHIVE_HOST + path
    index = raw / "reports" / (sha256(url.encode()).hexdigest() + ".json")
    if index.exists():
        source = SourceObject.model_validate_json(index.read_bytes())
        with gzip.open(raw / source.sha256[:2] / f"{source.sha256}.gz") as stream:
            data = stream.read(30_000_001)
        if len(data) > 30_000_000 or source.url != url or sha256(data).hexdigest() != source.sha256:
            raise SecError("Saved filing failed integrity checks.")
        return Fetched(
            url=url, sha256=source.sha256, retrieved_at=source.retrieved_at, from_cache=True, body=data.decode()
        )
    if not client:
        raise SecError("Primary filing missing from the local raw archive.")
    response = client.get(path)
    if not discard_html:
        source = save_raw(raw, response)
        _write_atomic(index, source.model_dump_json())
    return response


def disclosure_batch(
    client: ArchiveClient | None, raw: Path, cik: int, filings: Sequence[FilingRef], *, discard_html: bool = False
) -> IngestBatch:
    periodic = {f.period_end: f for f in filings if f.cik == cik and f.form in {"10-Q", "10-K"} and f.primary_document}
    passages = []
    findings = []
    sources = []
    for end in sorted(periodic, reverse=True)[:8]:
        filing = periodic[end]
        fetched = _report(client, raw, filing, discard_html)
        sources.append(source_object(fetched))
        try:
            sections = extract_mda(fetched.body, filing.form)
        except ExtractionError as exc:
            findings.append(
                Finding(
                    cik=cik,
                    accession=filing.accession,
                    severity="warn",
                    code=exc.code,
                    detail="No usable management discussion was extracted.",
                )
            )
        else:
            passages.extend(to_passages(sections, filing.accession))
        del fetched
    return IngestBatch(kind="disclosures", cik=cik, passages=passages, findings=findings, objects=sources)
