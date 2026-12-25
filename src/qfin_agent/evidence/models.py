"""Evidence records. Four different times are kept apart because they answer different questions.

- `period_end`: the business period a number describes.
- `published_at`: when the source released the document.
- `available_at`: the first moment an analyst could have used it.
- `retrieved_at`: when this project fetched a copy. Null when no fetch was recorded.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from qfin_agent.rag.retriever import Passage

Concept = Literal["net_sales", "gross_margin", "operating_expenses", "operating_income"]


def _to_utc(value: datetime) -> datetime:
    if not 1900 <= value.year <= 2200:
        raise ValueError("the year must be between 1900 and 2200")
    return value.astimezone(UTC)


UtcDatetime = Annotated[AwareDatetime, AfterValidator(_to_utc)]


class AvailabilityBasis(StrEnum):
    """How `available_at` is known."""

    OBSERVED = "observed"  # A system recorded the arrival.
    RECONSTRUCTED = "reconstructed_public"  # Inferred later from public release rules.
    FICTIONAL = "fictional"


class Extraction(StrEnum):
    """How numbers entered the store."""

    BUNDLED = "bundled_normalized"  # Shipped with this project, not parsed at run time.
    SEC_API = "parsed_sec_api"  # Parsed from a fetched SEC companyfacts response.
    FICTIONAL = "fictional"


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Issuer(_Record):
    issuer_id: str
    name: str
    ticker: str
    aliases: list[str] = Field(default_factory=list)
    cik: str | None = None
    fictional: bool = False


class Fact(_Record):
    """One reported cell."""

    fact_id: str
    doc_id: str
    issuer: str
    concept: Concept
    scope: str
    months: int = Field(ge=1, le=12)
    period_end: date
    value: Decimal = Field(allow_inf_nan=False)
    currency: str = Field(min_length=3, max_length=3)
    scale: int = Field(gt=0)
    locator: str

    @property
    def amount(self) -> Decimal:
        """Value in single currency units, so different scales compare correctly."""
        return self.value * self.scale


class DocumentVersion(_Record):
    """One immutable version. A correction is a new version in the same family."""

    doc_id: str
    issuer: str
    family_id: str
    revision: int = Field(ge=1)
    corrects: str | None = None
    form: str
    title: str
    accession: str | None = None
    fiscal_year: int
    fiscal_quarter: int | None = Field(default=None, ge=1, le=4)
    period_end: date
    published_at: UtcDatetime | None
    available_at: UtcDatetime | None
    availability_basis: AvailabilityBasis
    availability_note: str = ""
    retrieved_at: UtcDatetime | None = None
    source_urls: list[str] = Field(default_factory=list)
    source_sha256: str | None = None
    extraction: Extraction
    facts: list[Fact] = Field(default_factory=list)
    passages: list[Passage] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistent(self) -> DocumentVersion:
        if self.published_at and self.available_at and self.available_at < self.published_at:
            raise ValueError("a document cannot be available before it is published")
        if (self.revision > 1) != (self.corrects is not None):
            raise ValueError("revisions after the first must name the version they correct")
        owners = {(f.doc_id, f.issuer) for f in self.facts} | {(p.doc_id, p.issuer) for p in self.passages}
        if owners - {(self.doc_id, self.issuer)}:
            raise ValueError("facts and passages must belong to their document and issuer")
        return self


class DocumentCard(_Record):
    """What a reader sees about a document used in an answer."""

    doc_id: str
    issuer: str
    form: str
    title: str
    accession: str | None
    revision: int
    corrects: str | None
    period_end: date
    published_at: datetime
    available_at: datetime
    availability_basis: AvailabilityBasis
    availability_note: str
    retrieved_at: datetime | None
    source_urls: list[str]
    extraction: Extraction
    content_sha256: str
