"""EDGAR submissions, availability and exact consolidated dollar observations."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from typing import Any

import httpx

from qfin_agent.data.sessions import NEW_YORK
from qfin_agent.financials.contracts import Entity, FilingRef, Finding, RawFact, Record, fact_id
from qfin_agent.sec import AFTER_HOURS, DATA_HOST, RETRY_STATUS, Fetched, SecClient, SecError

SINCE = date(2018, 1, 1)
PERIODIC = {"10-K", "10-Q", "10-Q/A", "10-K/A"}
TRANSITION = {"10-KT", "10-QT", "10-KT/A", "10-QT/A"}
JSON_LIMIT = 20_000_000
ARCHIVE_HOST = "https://www.sec.gov"


class DataClient(SecClient):
    """Keep the SEC client's cache, contact, retry and spacing policy. Bound decoded bytes too."""

    def _fetch(self, url: str) -> str:
        if not url.startswith(DATA_HOST + "/"):
            raise SecError("Invalid SEC path.")
        return self._bounded(url, JSON_LIMIT)

    def _bounded(self, url: str, limit: int) -> str:
        reason = "no attempt"
        for attempt in range(1, self._max_attempts + 1):
            self._sleep(self._interval_s * attempt**2)
            try:
                with self._client.stream("GET", url, headers=self._headers, follow_redirects=False) as response:
                    if response.status_code == 200:
                        body = bytearray()
                        for block in response.iter_bytes():
                            body.extend(block)
                            if len(body) > limit:
                                raise SecError("SEC response exceeds the size limit.")
                        try:
                            return body.decode("utf-8")
                        except UnicodeError as exc:
                            raise SecError("Invalid SEC text encoding.") from exc
                    if response.status_code == 403:
                        raise SecError("SEC refused the request. Check that SEC_USER_AGENT names a contact.")
                    reason = f"HTTP {response.status_code}"
                    if response.status_code not in RETRY_STATUS:
                        break
            except httpx.TransportError as exc:
                reason = type(exc).__name__
        raise SecError(f"SEC request failed: {reason}.")


class ArchiveClient(DataClient):
    """Fetch only EDGAR primary documents. The caller decides whether to retain HTML."""

    def get(self, path: str, *, max_age: timedelta = timedelta(0)) -> Fetched:  # noqa: ARG002
        if not re.fullmatch(r"/Archives/edgar/data/\d+/\d+/[\w-][\w.-]*", path, re.ASCII):
            raise SecError("Invalid primary document path.")
        url = ARCHIVE_HOST + path
        body = self._bounded(url, 30_000_000)
        return Fetched(
            url=url,
            sha256=sha256(body.encode()).hexdigest(),
            body=body,
            retrieved_at=datetime.now(UTC),
            from_cache=False,
        )


@lru_cache(maxsize=128)
def holidays(year: int) -> frozenset[date]:
    """Federal holidays, including a Saturday New Year observed on the preceding Friday."""
    days = set()
    fixed = [date(year, 1, 1), date(year, 7, 4), date(year, 11, 11), date(year, 12, 25), date(year + 1, 1, 1)]
    if year >= 2021:
        fixed.append(date(year, 6, 19))
    for day in fixed:
        days.add(day + timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0)))
    for month, weekday, week in [(1, 0, 3), (2, 0, 3), (9, 0, 1), (10, 0, 2), (11, 3, 4)]:
        first = date(year, month, 1)
        days.add(first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (week - 1)))
    last = date(year, 5, 31)
    days.add(last - timedelta(days=last.weekday()))
    return frozenset(days)


def release_time(accepted: datetime) -> datetime:
    if accepted.utcoffset() is None:
        raise ValueError("Missing acceptance time zone.")
    local = accepted.astimezone(NEW_YORK)
    day = local.date()
    if local.time() <= AFTER_HOURS and day.weekday() < 5 and day not in holidays(day.year):
        return accepted.astimezone(UTC)
    day += timedelta(days=1)
    while day.weekday() >= 5 or day in holidays(day.year):
        day += timedelta(days=1)
    return datetime.combine(day, time(6), NEW_YORK).astimezone(UTC)


def _json(body: str, cik: int | None) -> dict[str, Any]:
    if len(body.encode()) > JSON_LIMIT:
        raise SecError("SEC response exceeds the size limit.")
    data = json.loads(body, parse_float=Decimal)
    if not isinstance(data, dict):
        raise SecError("Expected an SEC JSON object.")
    if cik is not None and str(data["cik"]).lstrip("0") != str(cik):
        raise SecError("SEC CIK mismatch.")
    return data


def _entity(data: dict[str, Any], cik: int) -> Entity:
    sic = int(data["sic"]) if data.get("sic") else None
    tickers = data["tickers"]
    names = [data["name"], *(item["name"] for item in data.get("formerNames", []))]
    simple = [
        re.sub(r"[, .]+(?:inc|corp|corporation|incorporated|ltd|llc)\.?\s*(?:/\w+)?$", "", n, flags=re.I) for n in names
    ]
    return Entity(
        cik=cik,
        issuer_id=tickers[0] if tickers else f"CIK{cik:010d}",
        name=names[0],
        tickers=tickers,
        aliases=sorted(set([*names, *simple, *tickers])),
        sic=sic,
        fiscal_year_end=data.get("fiscalYearEnd") or "",
        template="financial" if sic is not None and 6000 <= sic <= 6799 else "general",
    )


def _index(index: dict[str, Any], cik: int, since: date) -> list[FilingRef]:
    columns = ("accessionNumber", "form", "reportDate", "filingDate", "acceptanceDateTime", "items", "primaryDocument")
    if not all(isinstance(index[c], list) and len(index[c]) == len(index["form"]) for c in columns):
        raise SecError("Inconsistent filing index columns.")
    filings = []
    for i, form in enumerate(index["form"]):
        items = [x.strip() for x in index["items"][i].split(",") if x.strip()]
        if form not in PERIODIC | TRANSITION and not (form == "8-K" and "2.02" in items):
            continue
        filed = date.fromisoformat(index["filingDate"][i])
        if filed < since:
            continue
        accepted = datetime.fromisoformat(index["acceptanceDateTime"][i])
        filings.append(
            FilingRef(
                cik=cik,
                accession=index["accessionNumber"][i],
                form=form,
                items=items,
                period_end=date.fromisoformat(index["reportDate"][i]),
                filed_on=filed,
                accepted_at=accepted,
                available_at=release_time(accepted),
                primary_document=index["primaryDocument"][i],
            )
        )
    return filings


def filing_index(client: SecClient, cik: int, since: date = SINCE) -> tuple[Entity, list[FilingRef], list[Fetched]]:
    if not 0 < cik < 10**10:
        raise SecError("Invalid CIK.")
    sources = [client.get(f"/submissions/CIK{cik:010d}.json")]
    try:
        data = _json(sources[0].body, cik)
        entity = _entity(data, cik)
        index = data["filings"]
        filings = _index(index["recent"], cik, since)
        for file in index["files"]:
            if date.fromisoformat(file["filingTo"]) < since:
                continue
            if not re.fullmatch(rf"CIK{cik:010d}-submissions-\d+\.json", file["name"]):
                raise SecError("Invalid filing index filename.")
            sources.append(client.get("/submissions/" + file["name"]))
            older = _json(sources[-1].body, None)
            if "cik" in older and int(older["cik"]) != cik:
                raise SecError("SEC CIK mismatch.")
            filings.extend(_index(older, cik, since))
        by_id = {f.accession: f for f in filings}
        if any(f != by_id[f.accession] for f in filings):
            raise SecError("Conflicting filing headers.")
        return entity, list(by_id.values()), sources
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise SecError("Malformed SEC submissions index.") from exc


class ParsedFacts(Record):
    facts: list[RawFact]
    findings: list[Finding]
    orphans: int
    unmapped_tags: list[str]


def parse_companyfacts(
    body: str, cik: int, filings: Mapping[str, FilingRef], tags: frozenset[str], since: date = SINCE
) -> ParsedFacts:
    facts: dict[tuple[str, str, date | None, date, Decimal], RawFact] = {}
    findings = []
    unmapped = []
    try:
        gaap = _json(body, cik)["facts"]["us-gaap"]
        for tag, concept in gaap.items():
            units = concept["units"]
            if tag not in tags:
                if "USD" in units and re.search("Revenue|Sales|Cost|Expense|Income|Profit", tag):
                    unmapped.append(tag)
                continue
            for row in units.get("USD", []):
                if row["form"] not in PERIODIC | TRANSITION:
                    continue
                end = date.fromisoformat(row["end"])
                if end < since:
                    continue
                accession = row["accn"]
                start = date.fromisoformat(row["start"]) if "start" in row else None
                if accession not in filings:
                    findings.append(
                        Finding(
                            cik=cik,
                            code="orphan_accession",
                            severity="warn",
                            accession=accession,
                            detail=f"{tag} {start} to {end} has no filing time.",
                        )
                    )
                    continue
                filing = filings[accession]
                if filing.cik != cik or filing.form != row["form"] or filing.accession != accession:
                    raise SecError("Companyfacts disagrees with the filing index.")
                if (start and start > end) or type(row["val"]) not in (int, Decimal):
                    raise SecError("Invalid SEC fact.")
                value = Decimal(row["val"])
                key = accession, tag, start, end, value
                if key not in facts:
                    facts[key] = RawFact(
                        fact_id=fact_id(accession, tag, "USD", start, end, value),
                        cik=cik,
                        accession=accession,
                        tag=tag,
                        unit="USD",
                        start=start,
                        end=end,
                        value=value,
                    )
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise SecError("Malformed SEC companyfacts.") from exc
    return ParsedFacts(
        facts=list(facts.values()), findings=findings, orphans=len(findings), unmapped_tags=sorted(unmapped)
    )
