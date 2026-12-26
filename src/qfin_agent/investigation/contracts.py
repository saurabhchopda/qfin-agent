"""Public investigation audit trail. No provider text, hidden reasoning or wall-clock data."""

from datetime import date
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from qfin_agent.margins import Bridge, MarginComparison

Specialist = Literal["statements", "disclosure", "market"]
Role = Literal["supervisor", "statements", "disclosure", "market", "reviewer"]
Kind = Literal["comparison", "bridge", "cause", "premise", "market"]
Status = Literal["supported", "contradicted", "insufficient"]
Action = Literal[
    "assignment",
    "tool",
    "verification",
    "objection",
    "revision",
    "retry",
    "fallback",
    "completion",
    "selection",
    "decision",
]


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Task(Record):
    task_id: str
    role: Specialist
    purpose: Kind
    metric: str
    months: int
    period_end: date
    depends_on: list[str] = Field(default_factory=list)
    premise: Literal["up", "down", "flat"] | None = None


class Source(Record):
    evidence_id: str
    kind: Literal["cell", "passage", "market"]
    doc_id: str
    locator: str
    scope: str
    text: str


class Finding(Record):
    claim_id: str
    task_id: str
    author: Specialist
    kind: Kind
    assertion: str
    subject: str
    metric: str
    months: int
    period_end: date
    scope: str
    evidence_ids: list[str]
    calculation_ids: list[str] = Field(default_factory=list)
    rejects_premise: bool = False


class Verdict(Record):
    claim_id: str
    status: Status
    reason: str
    checked_ids: list[str]


class Objection(Record):
    claim_id: str
    requirement: str


class Revision(Record):
    claim_id: str
    replacement_id: str | None


class Event(Record):
    role: Role
    action: Action
    detail: str
    task_id: str | None = None
    claim_id: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class Investigation(Record):
    mode: Literal["offline", "scripted", "live", "fallback"]
    request_version: str = "investigation-1"
    graph_version: str = "supervisor-1"
    tool_version: str = "filing-tools-1"
    snapshot: str
    tasks: list[Task]
    claims: list[Finding]
    calculations: dict[str, MarginComparison | Bridge]
    verdicts: list[Verdict]
    accepted_ids: list[str]
    objections: list[Objection]
    revisions: list[Revision]
    sources: list[Source]
    events: list[Event]
    unresolved: list[str]
    contrary_ids: list[str]
    limitations: list[str]

    @model_validator(mode="after")
    def _linked_findings(self) -> Self:
        tasks = {task.task_id: task for task in self.tasks}
        claims = {claim.claim_id: claim for claim in self.claims}
        sources = {source.evidence_id for source in self.sources}
        supported = {v.claim_id for v in self.verdicts if v.status == "supported"}
        if (
            len(tasks) != len(self.tasks)
            or len(claims) != len(self.claims)
            or len(sources) != len(self.sources)
            or len(self.verdicts) != len(claims)
            or {v.claim_id for v in self.verdicts} != claims.keys()
        ):
            raise ValueError("Every claim needs one verdict and unique record identifiers.")
        for claim in self.claims:
            task = tasks.get(claim.task_id)
            if not task or task.role != claim.author or task.purpose != claim.kind:
                raise ValueError("Unknown or mismatched claim assignment.")
        for key in self.accepted_ids:
            if key not in supported:
                raise ValueError("Cannot publish an unverified claim.")
            finding = claims[key]
            if (
                not finding.evidence_ids
                or set(finding.evidence_ids) - sources
                or set(finding.calculation_ids) - self.calculations.keys()
            ):
                raise ValueError("Published claim has an unresolved reference.")
        for change in self.revisions:
            original = claims.get(change.claim_id)
            if not original or original.claim_id in self.accepted_ids:
                raise ValueError("Invalid disputed claim.")
            if change.replacement_id:
                revised = claims.get(change.replacement_id)
                if not revised or revised.task_id != original.task_id or revised.evidence_ids == original.evidence_ids:
                    raise ValueError("A revision needs new evidence for the same task.")
        return self


class Usage(Record):
    provider_attempts: int
    tool_calls: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
