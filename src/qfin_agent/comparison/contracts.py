"""Wire format, publication invariants and internal graph messages."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Literal, Protocol, Self

from pydantic import Field, model_validator

from qfin_agent.evidence.models import UtcDatetime
from qfin_agent.financials.contracts import Basis as Basis
from qfin_agent.financials.contracts import Cell, Entity, Finding, Node, Record
from qfin_agent.investigation.contracts import Action, Usage

COMPARISON_SCHEMA = "comparison-1"
ConclusionKind = Literal["leader", "split", "none_qualifies", "tie", "insufficient", "descriptive"]
ChallengeTest = Literal[
    "endpoint_definition",
    "same_quarter_breadth",
    "drop_one_quarter",
    "period_skew",
    "extra_week",
    "definition_mismatch",
    "restated_input",
    "non_operating_income",
    "single_source_step",
    "revenue_definition",
    "unmapped_item",
    "newer_release",
    "denominator",
]
CheckName = Literal[
    "eligible", "lineage", "roll_forward", "identity", "alignment", "ranking", "bridge", "text_numbers", "commentary"
]
Role = Literal["system", "supervisor", "disclosure", "challenger", "reviewer"]


class Window(Record):
    kind: Literal["two_ttm", "ttm", "latest_quarter", "fiscal_year"] = "two_ttm"
    quarters: Literal[4, 8] = 8


class ComparisonRequest(Record):
    question: str = Field(min_length=3, max_length=500)
    as_of: UtcDatetime
    issuers: list[str] = Field(default_factory=list, max_length=5)
    metrics: list[str] = Field(default_factory=list, max_length=8)
    window: Window | None = None
    mode: Literal["offline", "model"] = "offline"
    feedback: bool = False
    commentary: bool = True
    max_calls: int = Field(16, ge=0, le=60)
    max_tools: int = Field(48, ge=8, le=160)
    concurrency: int = Field(3, ge=1, le=6)
    deadline_s: float = Field(60, gt=5, le=180, allow_inf_nan=False)


class Condition(Record):
    metric_id: str
    direction: Literal["up", "down"]


class Unsupported(Record):
    term: str
    reason: str
    measurable: list[str]


class ComparisonIntent(Record):
    status: Literal["ok", "clarify", "unsupported"]
    issuers: list[str]
    goal: Literal["rank_change", "rank_level", "describe", "explain_difference"]
    objective: str | None = None
    theme: str | None = None
    order: Literal["max", "min"] = "max"
    conditions: list[Condition] = Field(default_factory=list)
    metrics: list[str]
    window: Window = Field(default_factory=Window)
    wants_explanation: bool = False
    unsupported: list[Unsupported] = Field(default_factory=list)
    message: str = ""
    options: list[str] = Field(default_factory=list)
    reading: str
    parser: str = "rules-1"


class IssuerWindow(Record):
    issuer_id: str
    quarter_ends: list[date]
    weeks: list[int]
    skew_days: int
    newer_quarter_excluded: date | None = None


class RankRow(Record):
    issuer_id: str
    position: int | None
    cell_id: str | None
    qualifies: bool | None
    reason: str


class Ranking(Record):
    definition: str = Field(min_length=1)
    metric_id: str
    order: Literal["max", "min"]
    rows: list[RankRow]
    leader: str | None
    primary: bool


class BridgeRow(Record):
    line: str
    contribution_bps: Decimal
    node_id: str


class CostBridge(Record):
    kind: Literal["over_time", "between_companies"]
    subject: str
    baseline: str
    total_bps: Decimal
    rows: list[BridgeRow]
    other_bps: Decimal
    complete: bool
    total_node_id: str | None = None
    other_node_id: str | None = None


class Conclusion(Record):
    kind: ConclusionKind
    strength: Literal["stable", "definition_dependent", "partial"] | None = None
    leader: str | None = None
    headline: str
    detail: str


class ComparisonClaim(Record):
    claim_id: str
    kind: Literal["value", "ranking", "driver", "commentary", "interpretation"]
    text: str
    issuer_ids: list[str]
    cell_ids: list[str]
    passage_ids: list[str]
    status: Literal["supported", "related", "withdrawn"]


Claim = ComparisonClaim


class Challenge(Record):
    test: ChallengeTest
    severity: Literal["blocks", "qualifies", "informs"]
    finding: str
    cell_ids: list[str]


class CheckResult(Record):
    check: CheckName
    status: Literal["pass", "fail", "not_run"]
    detail: str
    subject_ids: list[str]


class FactCard(Record):
    fact_id: str
    issuer_id: str
    concept: str
    tag: str
    unit: str
    value: Decimal
    start: date | None
    end: date
    accession: str
    form: str
    filed_on: date
    available_at: UtcDatetime
    url: str


class PassageCard(Record):
    passage_id: str
    issuer_id: str
    accession: str
    form: str
    period_end: date
    headings: list[str]
    text: str = Field(max_length=1500)
    available_at: UtcDatetime
    url: str


class IssuerFailure(Record):
    issuer_id: str
    code: str
    detail: str


class ComparisonEvent(Record):
    role: Role
    action: Action
    detail: str
    issuer_id: str | None = None
    node: str
    task_id: str | None = None
    claim_id: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class ComparisonVersions(Record):
    code: str
    record_schema: Literal["comparison-1"] = "comparison-1"
    graph: str
    concepts: str
    concepts_sha256: str
    metrics: str
    availability_rule: str
    extractor: str | None
    parser: str
    data_sha256: str
    prompt: str | None
    language_model: str | None


class ComparisonSidecar(Record):
    trace_id: str
    started_at: UtcDatetime
    duration_ms: float
    usage: Usage
    ingest_watermark: int


class ComparisonRecord(Record):
    comparison_id: str = Field(pattern="^cmp-[a-f0-9]{16}$")
    request: ComparisonRequest
    intent: ComparisonIntent
    status: Literal["answered", "partial", "clarify", "abstain"]
    conclusion: Conclusion
    windows: list[IssuerWindow]
    cells: list[Cell]
    rankings: list[Ranking]
    bridges: list[CostBridge]
    claims: list[Claim]
    challenges: list[Challenge]
    checks: list[CheckResult]
    nodes: dict[str, Node]
    facts: dict[str, FactCard]
    passages: dict[str, PassageCard]
    failures: list[IssuerFailure]
    limitations: list[str]
    events: list[ComparisonEvent]
    mode: Literal["offline", "scripted", "live", "fallback"]
    versions: ComparisonVersions
    orders_placed: Literal[0] = 0

    @model_validator(mode="after")
    def linked(self) -> Self:
        cells = {c.cell_id: c for c in self.cells}
        if len(cells) != len(self.cells) or len({c.claim_id for c in self.claims}) != len(self.claims):
            raise ValueError("Duplicate cell or claim.")
        if len({w.issuer_id for w in self.windows}) != len(self.windows):
            raise ValueError("Duplicate issuer window.")
        if any(k != v.fact_id for k, v in self.facts.items()) or any(
            k != p.passage_id for k, p in self.passages.items()
        ):
            raise ValueError("Mismatched source ID.")
        if any(item.available_at > self.request.as_of for item in self.facts.values()) or any(
            p.available_at > self.request.as_of for p in self.passages.values()
        ):
            raise ValueError("Ineligible evidence.")
        self._lineage()
        for cell in self.cells:
            if cell.status == "available":
                node = self.nodes.get(cell.node_id or "")
                if node is None or (node.value, node.unit) != (cell.value, cell.unit):
                    raise ValueError("Cell has no matching node.")
        for bridge in self.bridges:
            if any(row.node_id not in self.nodes for row in bridge.rows) or any(
                key is not None and key not in self.nodes for key in (bridge.total_node_id, bridge.other_node_id)
            ):
                raise ValueError("Unresolved bridge.")
        for ranking in self.rankings:
            if len({r.issuer_id for r in ranking.rows}) != len(ranking.rows):
                raise ValueError("Duplicate ranking row.")
            for row in ranking.rows:
                if row.cell_id is not None and (
                    row.cell_id not in cells or cells[row.cell_id].issuer_id != row.issuer_id
                ):
                    raise ValueError("Unresolved ranking.")
        for claim in self.claims:
            if set(claim.passage_ids) - self.passages.keys() or set(claim.cell_ids) - cells.keys():
                raise ValueError("Unresolved claim.")
            if claim.status == "supported" and not (claim.cell_ids or claim.passage_ids):
                raise ValueError("Uncited claim.")
            if claim.status == "withdrawn" and claim.text and claim.text in self.conclusion.headline:
                raise ValueError("Withdrawn claim in headline.")
        if any(set(c.cell_ids) - cells.keys() for c in self.challenges):
            raise ValueError("Unresolved challenge.")
        if self.status == "answered":
            passed = {check.check for check in self.checks if check.status == "pass"}
            if {"eligible", "lineage", "ranking", "text_numbers"} - passed or any(
                c.status == "fail" for c in self.checks
            ):
                raise ValueError("Cannot publish an unverified answer.")
        primary = [r for r in self.rankings if r.primary]
        leader = self.conclusion.leader
        if len(primary) > 1 or (leader is not None) != (self.conclusion.kind == "leader"):
            raise ValueError("Invalid conclusion.")
        if leader and (
            not primary
            or leader != primary[0].leader
            or not any(row.issuer_id == leader and row.position == 1 and row.qualifies for row in primary[0].rows)
        ):
            raise ValueError("Leader disagrees with primary ranking.")
        return self

    def _lineage(self) -> None:
        visited: set[str] = set()
        active: set[str] = set()

        def visit(key: str) -> None:
            if key in visited:
                return
            node = self.nodes.get(key)
            if not node or node.node_id != key or key in active:
                raise ValueError("Missing or cyclic lineage.")
            if node.op == "fact":
                fact = self.facts.get(node.fact_id or "")
                if (
                    not fact
                    or node.inputs
                    or (node.unit, node.value, node.start, node.end) != (fact.unit, fact.value, fact.start, fact.end)
                ):
                    raise ValueError("Invalid fact leaf.")
            elif node.fact_id is not None or not node.inputs:
                raise ValueError("Invalid operation.")
            active.add(key)
            for parent in node.inputs:
                visit(parent)
            active.remove(key)
            visited.add(key)

        for key in self.nodes:
            visit(key)


class Panel(Protocol):
    @property
    def entity(self) -> Entity: ...


@dataclass(frozen=True)
class ComparisonPlan:
    intent: ComparisonIntent
    as_of: datetime
    windows: dict[str, IssuerWindow]
    metrics: list[str]
    failures: list[IssuerFailure]
    watermark: int
    concepts_sha256: str


@dataclass(frozen=True)
class IssuerTask:
    issuer_id: str
    cik: int
    window: IssuerWindow
    metrics: list[str]


@dataclass(frozen=True)
class IssuerResult:
    issuer_id: str
    panel: Panel | None
    cells: list[Cell]
    nodes: dict[str, Node]
    findings: list[Finding]
    failure: IssuerFailure | None


@dataclass(frozen=True)
class LineTask:
    task_id: str
    issuer_id: str
    line: str
    accessions: list[str]
    exclude: frozenset[str] = frozenset()
    scoped: bool = False


@dataclass(frozen=True)
class CommentaryResult:
    task: LineTask
    claim: Claim | None
    passages: list[PassageCard]
    error: str = ""


@dataclass(frozen=True)
class Draft:
    cells: list[Cell]
    nodes: dict[str, Node]
    facts: dict[str, FactCard]
    rankings: list[Ranking]
    bridges: list[CostBridge]
    claims: list[Claim]
    conclusion: Conclusion
    passages: dict[str, PassageCard] = field(default_factory=dict)
    challenges: list[Challenge] = field(default_factory=list)


@dataclass(frozen=True)
class ComparisonObjection:
    subject: str
    check: CheckName
    requirement: str
    task_id: str | None = None


@dataclass(frozen=True)
class Verification:
    checks: list[CheckResult]
    objections: list[ComparisonObjection]
