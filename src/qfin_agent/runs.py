"""Run records: the single artifact behind the CLI, the API and the analyst view."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import uuid
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

import structlog
from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, model_validator

from qfin_agent.evidence.models import DocumentCard, UtcDatetime
from qfin_agent.forecast.contracts import VolatilityEstimate
from qfin_agent.investigation.contracts import Investigation, Usage
from qfin_agent.llm import ProviderCall
from qfin_agent.margins import Bridge, MarginComparison
from qfin_agent.models.schemas import Claim
from qfin_agent.policy import PolicyConfig, PolicyResult, PortfolioSnapshot
from qfin_agent.questions import Interpretation

SCHEMA_VERSION = "run-1"


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AnalysisRequest(_Record):
    """One analyst question, pinned to an instant."""

    question: str = Field(min_length=3, max_length=500)
    as_of: UtcDatetime
    issuer: str | None = Field(default=None, max_length=40)
    portfolio: PortfolioSnapshot | None = None
    portfolio_as_of: UtcDatetime | None = None
    proposed_weight: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    commentary: Literal["template", "model"] = "template"

    @model_validator(mode="after")
    def _portfolio_is_dated(self) -> AnalysisRequest:
        if (self.portfolio is None) != (self.portfolio_as_of is None):
            raise ValueError("portfolio and portfolio_as_of go together")
        if self.portfolio_as_of and self.portfolio_as_of > self.as_of:
            raise ValueError("the portfolio snapshot is newer than as_of")
        return self


class InvestigationRequest(AnalysisRequest):
    """Opt-in investigation with a shared ceiling across all specialists and retries."""

    mode: Literal["offline", "model"] = "offline"
    feedback: bool = True
    max_calls: int = Field(default=24, ge=0, le=60)
    max_tools: int = Field(default=24, ge=0, le=80)
    concurrency: int = Field(default=3, ge=1, le=6)
    deadline_s: float = Field(default=45, gt=0, le=180, allow_inf_nan=False)

    @model_validator(mode="after")
    def _no_separate_commentary(self) -> InvestigationRequest:
        if self.commentary != "template":
            raise ValueError("Use mode=model for investigation decisions.")
        return self


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    CLARIFY = "clarify"
    ABSTAIN = "abstain"


class Answer(_Record):
    status: AnswerStatus
    code: str
    headline: str
    detail: str
    options: list[str] = Field(default_factory=list)


class CitedPassage(_Record):
    passage_id: str
    doc_id: str
    section: str
    scope: str
    title: str
    text: str
    score: float


class Narrative(_Record):
    """Management's words, kept apart from the arithmetic."""

    states_cause: bool
    summary: str
    passages: list[CitedPassage]


class Commentary(_Record):
    """Optional prose. `mode` says what produced it; the facts above never depend on it."""

    mode: Literal["template", "model"]
    status: Literal["ok", "provider_failed", "rejected"]
    text: str
    claims: list[Claim] = Field(default_factory=list)
    call: ProviderCall | None = None


class RuleChange(_Record):
    field: str
    before: float
    after: float


class RunVersions(_Record):
    code: str
    run_schema: str = SCHEMA_VERSION
    corpus_sha256: str | None
    prompt: str | None
    language_model: str | None
    volatility_model: str | None
    policy: str


def _request_kind(value: Any) -> str:
    # v0.2 records predate investigation mode. Discriminate on read *and* on serialization.
    if isinstance(value, InvestigationRequest) or (isinstance(value, dict) and "mode" in value):
        return "investigation"
    return "analysis"


StoredRequest = Annotated[
    Annotated[AnalysisRequest, Tag("analysis")] | Annotated[InvestigationRequest, Tag("investigation")],
    Discriminator(_request_kind),
]


class RunRecord(_Record):
    """Deterministic output of one run. Wall-clock timing is stored in a separate file."""

    run_id: str
    parent_run_id: str | None = None
    kind: Literal["analysis", "counterfactual", "investigation"]
    request: StoredRequest
    interpretation: Interpretation
    answer: Answer
    comparison: MarginComparison | None = None
    competing: list[MarginComparison] = Field(default_factory=list)
    bridge: Bridge | None = None
    narrative: Narrative | None = None
    commentary: Commentary | None = None
    evidence: list[DocumentCard] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    review_flags: list[str] = Field(default_factory=list)
    policy: PolicyResult | None = None
    changed_rules: list[RuleChange] = Field(default_factory=list)
    forecast: VolatilityEstimate
    versions: RunVersions
    orders_placed: Literal[0] = 0
    investigation: Investigation | None = Field(default=None, exclude_if=lambda v: v is None)


class RunTiming(_Record):
    """Not part of the record: differs between identical runs."""

    trace_id: str
    started_at: UtcDatetime
    duration_ms: float
    usage: Usage | None = Field(default=None, exclude_if=lambda v: v is None)


def canonical(value: Any) -> str:
    def default(item: Any) -> Any:
        if isinstance(item, BaseModel):
            return item.model_dump(mode="json")
        if isinstance(item, Decimal):
            return str(item)
        raise TypeError(type(item).__name__)

    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=default)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def new_trace_id() -> str:
    """Reuse the caller's trace ID when there is one, so an API request and its run share it."""
    return structlog.contextvars.get_contextvars().get("trace_id") or uuid.uuid4().hex


class WriteOnceStore[T: BaseModel]:
    """Share immutable record storage, keeping path validation specific to each schema."""

    def __init__(self, root: Path, schema: type[T], prefix: str, sidecar: str):
        self._root, self._schema, self._prefix, self._sidecar = root, schema, prefix, sidecar

    def _folder(self, run_id: str) -> Path:
        raise NotImplementedError

    def _save(self, key: str, record: T, timing: BaseModel | None) -> Path:
        folder = self._folder(key)
        body = record.model_dump_json(indent=2) + "\n"
        target = folder / "record.json"
        if target.exists():
            if target.read_text("utf-8") != body:
                raise ValueError(f"{key} already exists with different content")
        else:
            _write_atomic(target, body)
        if timing and not (folder / self._sidecar).exists():
            _write_atomic(folder / self._sidecar, timing.model_dump_json(indent=2) + "\n")
        return folder

    def load(self, run_id: str) -> T:
        path = self._folder(run_id) / "record.json"
        if not path.exists():
            raise KeyError(run_id)
        return self._schema.model_validate_json(path.read_text("utf-8"))

    def list_ids(self) -> list[str]:
        return sorted(p.parent.name for p in self._root.glob(f"{self._prefix}*/record.json"))


class RunStore(WriteOnceStore[RunRecord]):
    def __init__(self, root: Path):
        super().__init__(root, RunRecord, "run-", "timing.json")

    def save(self, record: RunRecord, timing: RunTiming | None = None) -> Path:
        return self._save(record.run_id, record, timing)

    def _folder(self, run_id: str) -> Path:
        # IDs arrive from URLs and arguments, so only our own format may reach the filesystem.
        if not (run_id.startswith("run-") and run_id[4:].isalnum() and len(run_id) == 20):
            raise KeyError(run_id)
        return self._root / run_id


def _write_atomic(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent)
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write(body)
    os.replace(name, path)
