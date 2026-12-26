"""Optional refresh from SEC's public JSON APIs. Never used by the demo or tests.

SEC asks automated clients to declare who they are, so a `SEC_USER_AGENT` with a contact is required
and is sent as given. Requests are spaced, retried a fixed number of times and cached by content.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock_time
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from qfin_agent.data.sessions import NEW_YORK
from qfin_agent.evidence.models import AvailabilityBasis, Concept, DocumentVersion, Extraction, Fact

DATA_HOST = "https://data.sec.gov"
TAGS: dict[Concept, tuple[str, ...]] = {
    "net_sales": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
    "gross_margin": ("GrossProfit",),
    "operating_expenses": ("OperatingExpenses",),
    "operating_income": ("OperatingIncomeLoss",),
}
# Inclusive day counts that 52/53-week and calendar fiscal periods actually span.
SPANS = {3: (80, 100), 6: (170, 190), 9: (260, 285), 12: (350, 380)}
RETRY_STATUS = {429, 500, 502, 503, 504}
AFTER_HOURS = clock_time(17, 30)


class SecError(RuntimeError):
    """The refresh failed. The message is safe to show."""


class Fetched(BaseModel):
    """One response and its provenance."""

    model_config = ConfigDict(frozen=True)

    url: str
    sha256: str
    retrieved_at: datetime
    from_cache: bool
    body: str


class SecClient:
    def __init__(
        self,
        user_agent: str | None,
        cache: Path,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = 3,
        interval_s: float = 0.2,
    ):
        if not user_agent or not user_agent.strip():
            raise SecError(
                "Set SEC_USER_AGENT to a name and contact address. SEC requires automated clients to declare one."
            )
        self._headers = {"User-Agent": user_agent.strip(), "Accept-Encoding": "gzip"}
        self._cache = cache
        self._client = client or httpx.Client(timeout=20)
        self._sleep, self._max_attempts, self._interval_s = sleep, max_attempts, interval_s

    def get(self, path: str, *, max_age: timedelta = timedelta(hours=24)) -> Fetched:
        """Return a cached response younger than `max_age`, otherwise fetch it."""
        url = f"{DATA_HOST}{path}"
        entry = self._cache / f"{hashlib.sha256(url.encode()).hexdigest()}.json"
        if entry.exists():
            cached = Fetched.model_validate_json(entry.read_text("utf-8"))
            intact = hashlib.sha256(cached.body.encode()).hexdigest() == cached.sha256
            if intact and datetime.now(UTC) - cached.retrieved_at < max_age:
                return cached.model_copy(update={"from_cache": True})
        body = self._fetch(url)
        fetched = Fetched(
            url=url,
            sha256=hashlib.sha256(body.encode()).hexdigest(),
            retrieved_at=datetime.now(UTC),
            from_cache=False,
            body=body,
        )
        self._cache.mkdir(parents=True, exist_ok=True)
        entry.write_text(fetched.model_dump_json(), "utf-8")
        return fetched

    def _fetch(self, url: str) -> str:
        reason = "no attempt was made"
        for attempt in range(1, self._max_attempts + 1):
            self._sleep(self._interval_s * attempt**2)
            try:
                response = self._client.get(url, headers=self._headers)
            except httpx.TransportError as exc:
                reason = type(exc).__name__
                continue
            if response.status_code == httpx.codes.OK:
                return response.text
            reason = f"HTTP {response.status_code}"
            if response.status_code == httpx.codes.FORBIDDEN:
                raise SecError("SEC refused the request. Check that SEC_USER_AGENT names a contact.")
            if response.status_code not in RETRY_STATUS:
                break
        raise SecError(f"SEC request failed: {reason}.")


def first_usable(accepted: datetime) -> datetime:
    """Filings accepted after 17:30 New York time are released at 06:00 the next weekday.

    Federal holidays are not modelled, so a holiday-eve filing can be up to a day too early.
    """
    local = accepted.astimezone(NEW_YORK)
    if local.time() <= AFTER_HOURS and local.weekday() < 5:
        return accepted.astimezone(UTC)
    day = local.date() + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return datetime.combine(day, clock_time(6), tzinfo=NEW_YORK).astimezone(UTC)


def _months(start: str, end: str) -> int | None:
    days = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
    return next((months for months, (low, high) in SPANS.items() if low <= days <= high), None)


def parse_filing(issuer: str, accession: str, facts: Fetched, submissions: Fetched) -> DocumentVersion:
    """Build a document from one accession in the companyfacts and submissions responses."""
    recent = json.loads(submissions.body)["filings"]["recent"]
    if accession not in recent["accessionNumber"]:
        raise SecError(f"Accession {accession} is not in the issuer's recent filings.")
    row = {key: values[recent["accessionNumber"].index(accession)] for key, values in recent.items() if values}
    if row["form"].endswith("/A"):
        raise SecError("Amendments must be linked to the filing they correct, which this API does not state.")
    accepted = datetime.fromisoformat(row["acceptanceDateTime"])
    period_end = date.fromisoformat(row["reportDate"])
    doc_id = f"{issuer}-{accession}"
    gaap: dict[str, Any] = json.loads(facts.body)["facts"]["us-gaap"]

    cells: dict[str, Fact] = {}
    fiscal: tuple[int, str] | None = None
    for concept, tags in TAGS.items():
        for tag in tags:
            rows = [r for r in gaap.get(tag, {}).get("units", {}).get("USD", []) if r["accn"] == accession]
            for item in rows:
                months = _months(item["start"], item["end"]) if "start" in item else None
                if months is None:
                    continue
                fiscal = (item["fy"], item["fp"])
                key = f"{doc_id}:{concept}:consolidated:{months}m:{item['end']}"
                fact = Fact(
                    fact_id=key,
                    doc_id=doc_id,
                    issuer=issuer,
                    concept=concept,
                    scope="consolidated",
                    months=months,
                    period_end=date.fromisoformat(item["end"]),
                    value=Decimal(str(item["val"])),
                    currency="USD",
                    scale=1,
                    locator=f"companyfacts us-gaap:{tag}, {item['start']} to {item['end']}",
                )
                if key in cells and cells[key].value != fact.value:
                    raise SecError(f"The filing reports two values for {concept} in one period.")
                cells.setdefault(key, fact)
            if rows:
                break  # Never mix revenue definitions within one filing.
    if not cells or fiscal is None:
        raise SecError("The filing has no usable income statement facts.")
    year, quarter = fiscal
    return DocumentVersion(
        doc_id=doc_id,
        issuer=issuer,
        family_id=doc_id,
        revision=1,
        form=row["form"],
        title=f"{issuer} Form {row['form']}, period ended {period_end}",
        accession=accession,
        fiscal_year=year,
        fiscal_quarter=int(quarter[1]) if quarter.startswith("Q") else None,
        period_end=period_end,
        published_at=accepted,
        available_at=first_usable(accepted),
        availability_basis=AvailabilityBasis.RECONSTRUCTED,
        availability_note="Inferred from the EDGAR acceptance time and release hours. No system observed the arrival.",
        retrieved_at=facts.retrieved_at,
        source_urls=[facts.url, submissions.url],
        source_sha256=facts.sha256,
        extraction=Extraction.SEC_API,
        facts=list(cells.values()),
    )


def reconcile(stored: DocumentVersion, fetched: DocumentVersion) -> tuple[int, list[str]]:
    """Compare a stored filing with SEC's data. Returns the matching count and a line per disagreement."""
    ours, theirs = ({f.fact_id: f for f in doc.facts} for doc in (stored, fetched))
    shared = sorted(ours.keys() & theirs.keys())
    different = [
        f"{key}: stored {ours[key].amount:,}, SEC {theirs[key].amount:,}"
        for key in shared
        if ours[key].amount != theirs[key].amount
    ]
    return len(shared) - len(different), different


def refresh_filing(client: SecClient, issuer: str, cik: str, accession: str) -> DocumentVersion:
    """Fetch and parse one filing."""
    number = cik.zfill(10)
    if not number.isdigit():
        raise SecError("CIK must be numeric.")
    facts = client.get(f"/api/xbrl/companyfacts/CIK{number}.json")
    return parse_filing(issuer, accession, facts, client.get(f"/submissions/CIK{number}.json"))
