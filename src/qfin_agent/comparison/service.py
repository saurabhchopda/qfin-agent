"""Turn a pinned question into a verifiable, content-addressed record."""

import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import structlog

from qfin_agent import __version__
from qfin_agent.comparison.alignment import Coverage, align, plan
from qfin_agent.comparison.budget import RunBudget
from qfin_agent.comparison.contracts import (
    ComparisonEvent,
    ComparisonIntent,
    ComparisonPlan,
    ComparisonRecord,
    ComparisonRequest,
    ComparisonSidecar,
    ComparisonVersions,
    Conclusion,
    IssuerFailure,
)
from qfin_agent.comparison.intent import interpret
from qfin_agent.comparison.records import ComparisonStore, Reproduction
from qfin_agent.comparison.workflow import ComparisonWorkflow, Options, unavailable
from qfin_agent.financials.bundle import load_snapshot
from qfin_agent.financials.contracts import AVAILABILITY_RULE
from qfin_agent.financials.panel import FinancialPanel
from qfin_agent.financials.registry import METRIC_VERSION, load_concepts, load_glossary
from qfin_agent.financials.store import FinancialStore
from qfin_agent.llm import ChatProvider, OpenAIProvider
from qfin_agent.runs import digest, new_trace_id

logger = structlog.get_logger(__name__)


class ComparisonService:
    def __init__(self, workspace: Path, provider: ChatProvider | None = None):
        workspace.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.records = ComparisonStore(workspace / "comparisons")
        self.concepts = load_concepts(workspace / "concepts.local.json")
        self.glossary = load_glossary()
        self.store = FinancialStore(workspace / "evidence.sqlite")
        load_snapshot(self.store)

    def prepare(self, request: ComparisonRequest, watermark: int) -> tuple[ComparisonPlan, Options]:
        entities = self.store.entities(request.as_of, watermark)
        intent = interpret(request, entities, self.glossary)
        panels = {}
        failures = []
        if intent.status == "ok":
            for entity in entities:
                key = entity.issuer_id
                if key in intent.issuers:
                    try:
                        panels[key] = FinancialPanel.load(self.store, entity, request.as_of, self.concepts, watermark)
                    except Exception as exc:
                        logger.error("panel_failed", issuer=key, error_type=type(exc).__name__)
                        failures.append(
                            IssuerFailure(issuer_id=key, code="INTERNAL", detail="Unable to load statements.")
                        )
        alignment = align(panels, request.as_of, intent.window)
        pinned = plan(intent, alignment, Coverage(request.as_of, watermark, self.concepts.sha256))
        return replace(pinned, failures=failures + pinned.failures), Options(request, panels, self.concepts)

    def versions(self, intent: ComparisonIntent, ids: list[str], provider: ChatProvider | None) -> ComparisonVersions:
        return ComparisonVersions(
            code=__version__,
            graph="compare-1",
            concepts=self.concepts.version,
            concepts_sha256=self.concepts.sha256,
            metrics=METRIC_VERSION,
            availability_rule=AVAILABILITY_RULE,
            extractor="mda-1",
            parser=intent.parser,
            data_sha256=digest(sorted(ids)),
            prompt="menus-1" if provider else None,
            language_model=provider.model if provider else None,
        )

    async def compare(self, request: ComparisonRequest) -> tuple[ComparisonRecord, ComparisonSidecar]:
        record, timing = await self.run(request, self.store.watermark())
        self.records.save(record, timing)
        return record, timing

    async def run(self, request: ComparisonRequest, watermark: int) -> tuple[ComparisonRecord, ComparisonSidecar]:
        start = time.perf_counter()
        stamp = datetime.now(UTC)
        budget = RunBudget.start(request, self.provider)
        pinned, options = self.prepare(request, watermark)
        intent = pinned.intent
        events: list[ComparisonEvent] = []
        checks = []
        failures = list(pinned.failures)
        limits = []
        if intent.status != "ok":
            status = "clarify" if intent.status == "clarify" else "abstain"
            detail = (
                "Available options include " + ", ".join(v.replace("_", " ") for v in intent.options) + "."
                if intent.options
                else ""
            )
            draft = replace(
                unavailable(intent.message),
                conclusion=Conclusion(kind="insufficient", headline=intent.message, detail=detail),
            )
        else:
            workflow = ComparisonWorkflow(pinned, self.store, budget, options)
            state = await workflow.execute()
            draft = state["draft"]
            events = state["events"]
            checks = state["verification"].checks
            failures.extend(r.failure for k, r in sorted(state["results"].items()) if r.failure)
            if state["corrected"] and state["excluded"]:
                limits.append(
                    "Verification excluded disputed inputs. Some sensitivity tests may no longer have enough quarters."
                )
            if not draft.cells or any(c.status == "fail" for c in checks):
                status = "abstain"
            elif not any(c.value is not None and c.metric_id in intent.metrics for c in draft.cells):
                status = "abstain"
                draft = replace(
                    draft,
                    conclusion=Conclusion(
                        kind="insufficient",
                        headline="No requested measure is available for comparison.",
                        detail="See the gaps for each company and period.",
                    ),
                )
            elif failures or draft.conclusion.strength == "partial" or draft.conclusion.kind == "insufficient":
                status = "partial"
            else:
                status = "answered"
            if intent.wants_explanation and not any(c.status == "supported" for c in draft.claims):
                if not request.commentary:
                    limits.append("Commentary was disabled.")
                elif not any(workflow.passages.values()):
                    limits.append("No management commentary is stored for these periods.")
                limits.append(
                    "No reconciled management explanation in the selected filings. The bridge is arithmetic only."
                )
            if request.mode == "model" and not budget.provider:
                events.append(
                    ComparisonEvent(node="dispatch", role="system", action="fallback", detail="Provider unavailable.")
                )
        for e in events:
            if e.action == "fallback" and e.detail not in limits:
                limits.append(e.detail)
        if any(e.action == "fallback" for e in events):
            mode = "fallback"
        elif budget.attempts:
            mode = "live" if isinstance(budget.provider, OpenAIProvider) else "scripted"
        else:
            mode = "offline"
        versions = self.versions(intent, [*draft.facts, *draft.passages], budget.provider)
        body = dict(
            intent=intent,
            status=status,
            conclusion=draft.conclusion,
            windows=list(pinned.windows.values()),
            cells=draft.cells,
            nodes=draft.nodes,
            facts=draft.facts,
            rankings=draft.rankings,
            bridges=draft.bridges,
            claims=draft.claims,
            passages=draft.passages,
            challenges=draft.challenges,
            checks=checks,
            failures=failures,
            limitations=limits,
            events=events,
            mode=mode,
            orders_placed=0,
        )
        key = "cmp-" + digest([request, versions, body])[:16]
        record = ComparisonRecord.model_validate(dict(body, comparison_id=key, request=request, versions=versions))
        timing = ComparisonSidecar(
            trace_id=new_trace_id(),
            started_at=stamp,
            duration_ms=(time.perf_counter() - start) * 1000,
            usage=budget.usage(),
            ingest_watermark=watermark,
        )
        return record, timing

    async def reproduce(self, comparison_id: str) -> Reproduction:
        record = self.records.load(comparison_id)
        if record.request.mode != "offline":
            return "model run, playback only"
        versions = self.versions(record.intent, [*record.facts, *record.passages], None)
        if versions.model_dump(exclude={"data_sha256"}) != record.versions.model_dump(exclude={"data_sha256"}):
            return "different code or registry version, playback only"
        watermark = self.records.timing(comparison_id).ingest_watermark
        if watermark > self.store.watermark() or len(self.store.facts_by_id(list(record.facts))) != len(record.facts):
            return "evidence missing in this workspace"
        replay, _ = await self.run(record.request, watermark)
        if set(record.passages) - replay.passages.keys():
            return "evidence missing in this workspace"
        return "identical" if record == replay else "mismatch"
