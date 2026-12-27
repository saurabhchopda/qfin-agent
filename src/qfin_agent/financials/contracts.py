"""Shared immutable financial data. All monetary values are decimal dollars."""

from datetime import date
from decimal import Decimal
from hashlib import sha256
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from qfin_agent.evidence.models import UtcDatetime
from qfin_agent.runs import digest

AVAILABILITY_RULE = "edgar-hours-2"
Unit = Literal["USD", "fraction", "bps", "times"]
Op = Literal["fact", "sum", "subtract", "divide", "average", "growth", "change_bps", "scale"]
Basis = Literal["quarter", "ttm", "ttm_prior", "change", "yoy", "endpoint", "instant"]
GapCode = Literal[
    "NOT_REPORTED",
    "NOT_IN_SOURCE",
    "NO_COMMON_VINTAGE",
    "BROKEN_SERIES",
    "CONFLICT",
    "REVENUE_DEFINITION",
    "STALE",
    "INCOMPARABLE_PERIODS",
    "NOT_APPLICABLE",
    "NOT_MEANINGFUL",
]


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Entity(Record):
    cik: int
    issuer_id: str
    name: str
    tickers: list[str]
    aliases: list[str]
    sic: int | None
    fiscal_year_end: str
    template: Literal["general", "financial"]


class FilingRef(Record):
    accession: str
    cik: int
    form: str
    period_end: date
    filed_on: date
    accepted_at: UtcDatetime
    available_at: UtcDatetime
    availability_rule: str = AVAILABILITY_RULE
    items: list[str] = Field(default_factory=list)
    primary_document: str = ""

    @model_validator(mode="after")
    def valid_times(self) -> Self:
        if self.available_at < self.accepted_at:
            raise ValueError("A filing cannot be usable before acceptance.")
        return self


def fact_id(accession: str, tag: str, unit: str, start: date | None, end: date, value: Decimal) -> str:
    body = f"{accession}|{tag}|{unit}|{start or ''}|{end}|{value}"
    return "f-" + sha256(body.encode()).hexdigest()[:20]


class RawFact(Record):
    fact_id: str
    cik: int
    accession: str
    tag: str
    unit: str
    start: date | None
    end: date
    value: Decimal


class FactRow(RawFact):
    form: str
    filed_on: date
    available_at: UtcDatetime


class PassageRow(Record):
    passage_id: str
    accession: str
    section: Literal["mda"] = "mda"
    ordinal: int
    headings: list[str]
    text: str
    text_sha256: str
    extractor_version: str = "mda-1"


class FinancialFinding(Record):
    cik: int
    code: str
    severity: Literal["block", "warn", "info"]
    accession: str = ""
    detail: str


Finding = FinancialFinding


class Gap(Record):
    code: GapCode
    concept: str
    period_end: date | None
    detail: str


def node_id(
    op: Op, inputs: list[str], value: Decimal, unit: Unit, start: date | None, end: date, fact_id: str | None = None
) -> str:
    # Equal amounts from distinct filings must never share a leaf.
    return (
        "n-" + digest([op, [fact_id] if fact_id else inputs, value, unit, str(start) if start else None, str(end)])[:16]
    )


class Node(Record):
    node_id: str
    op: Op
    label: str
    value: Decimal
    unit: Unit
    start: date | None
    end: date
    inputs: list[str]
    fact_id: str | None = None


class Cell(Record):
    cell_id: str
    issuer_id: str
    metric_id: str
    basis: Basis
    start: date | None
    end: date
    status: Literal["available", "gap"]
    value: Decimal | None
    unit: Unit
    node_id: str | None
    gap: Gap | None
    flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def complete(self) -> Self:
        available = self.status == "available"
        if (self.value is not None, self.node_id is not None, self.gap is None) != (available,) * 3:
            raise ValueError("Expected either a value and lineage or a typed gap.")
        return self
