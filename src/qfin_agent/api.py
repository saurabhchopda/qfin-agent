"""Local HTTP interface to the service the CLI uses.

It has no login, so it binds to this machine by default and answers only local host names.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, MutableMapping
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import structlog
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from qfin_agent import __version__
from qfin_agent.comparison.catalog import IssuerSummary, MetricCoverage, coverage, issuers
from qfin_agent.comparison.contracts import COMPARISON_SCHEMA, ComparisonRecord, ComparisonRequest, ComparisonSidecar
from qfin_agent.comparison.intent import resolve_as_of
from qfin_agent.comparison.records import ComparisonStore
from qfin_agent.comparison.report import APP, to_html, to_markdown
from qfin_agent.comparison.service import ComparisonService
from qfin_agent.financials.registry import METRICS, MetricSpec
from qfin_agent.llm import ChatProvider
from qfin_agent.policy import PolicyConfig
from qfin_agent.runs import (
    SCHEMA_VERSION,
    AnalysisRequest,
    InvestigationRequest,
    RunRecord,
    RunStore,
    RunTiming,
    new_trace_id,
)
from qfin_agent.service import counterfactual
from qfin_agent.workspace import open_service, render_view

logger = structlog.get_logger(__name__)
MAX_BODY_BYTES = 64 * 1024
LOCAL_HOSTS = ["localhost", "127.0.0.1", "[::1]"]

Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ScenarioRequest(_Body):
    """Re-judge a stored run under another position cap."""

    max_position_weight: float = Field(gt=0, le=1, allow_inf_nan=False)


class RunResponse(_Body):
    """`record` is deterministic. `timing` is not, and is absent for stored and derived runs."""

    source: Literal["fresh_run", "stored_output"]
    record: RunRecord
    timing: RunTiming | None = None


class Problem(_Body):
    code: str
    message: str
    trace_id: str


class Health(_Body):
    status: Literal["ok"] = "ok"
    code: str = __version__
    run_schema: str = SCHEMA_VERSION
    language_model: str | None
    comparison_schema: str | None = COMPARISON_SCHEMA


class ComparisonResponse(_Body):
    source: Literal["fresh_run", "stored_output"]
    record: ComparisonRecord
    timing: ComparisonSidecar


class ComparisonInput(ComparisonRequest):
    @field_validator("as_of", mode="before")
    @classmethod
    def resolve_date(cls, value: object) -> object:
        if isinstance(value, str):
            return resolve_as_of(value, "")
        return value


class StoredSummary(_Body):
    question: str
    as_of: datetime
    status: str
    headline: str
    kind: str


class ComparisonSummary(StoredSummary):
    comparison_id: str
    issuers: list[str]
    strength: str | None
    mode: str


class RunSummary(StoredSummary):
    run_id: str


def _page[T: StoredSummary](rows: dict[str, T], limit: int, before: str | None) -> list[T]:
    keys = sorted(rows, key=lambda k: (rows[k].as_of, k), reverse=True)
    if before is not None and before not in rows:
        raise KeyError(before)
    start = keys.index(before) + 1 if before else 0
    return [rows[k] for k in keys[start : start + limit]]


_ASSETS = {
    name: APP / name for name in ("app.js", "app.css", "report.js", "charts.js", "api.js", "table.js", "trace.js")
}
_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


class _Guard:
    """Give every request a trace ID, limit its body and turn a crash into a short error."""

    def __init__(self, app: Callable[..., Awaitable[None]]):
        self._app = app

    async def __call__(self, scope: MutableMapping[str, Any], receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        trace_id, size, started = new_trace_id(), 0, False

        async def limited() -> Message:
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > MAX_BODY_BYTES:
                raise HTTPException(413, f"The request body is larger than {MAX_BODY_BYTES} bytes.")
            return message

        async def traced(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                headers = MutableHeaders(scope=message)
                headers["x-trace-id"] = trace_id
                headers["x-content-type-options"] = "nosniff"
            await send(message)

        scope.setdefault("state", {})["trace_id"] = trace_id
        with structlog.contextvars.bound_contextvars(trace_id=trace_id):
            try:
                await self._app(scope, limited, traced)
            except Exception as exc:
                logger.error("request_crashed", path=scope["path"], error_type=type(exc).__name__)
                if started:
                    raise
                problem = Problem(
                    code="internal", message="The request failed. The log has details.", trace_id=trace_id
                )
                await JSONResponse(problem.model_dump(), 500)(scope, receive, traced)


def _problem(request: Request, status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(Problem(code=code, message=message, trace_id=request.state.trace_id).model_dump(), status)


def create_app(workspace: Path, provider: ChatProvider | None = None) -> FastAPI:
    runs = RunStore(workspace / "runs")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = open_service(workspace, provider)
        app.state.comparisons = ComparisonService(workspace, provider)
        try:
            yield
        finally:
            app.state.comparisons.store.close()

    problems: dict[int | str, dict[str, Any]] = {code: {"model": Problem} for code in (404, 413, 422, 500)}
    app = FastAPI(
        title="QFin analyst API",
        version=__version__,
        summary="Research only. No endpoint can place an order.",
        lifespan=lifespan,
        docs_url=None,  # The bundled documentation pages load scripts from a CDN.
        redoc_url=None,
        responses=problems,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)
    app.add_middleware(_Guard)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # The rejected input is left out: it may hold NaN, which is not JSON, or a portfolio.
        found = [f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}" for e in exc.errors()[:5]]
        return _problem(request, 422, "invalid_request", "; ".join(found))

    @app.exception_handler(StarletteHTTPException)
    async def refused(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        codes = {404: "not_found", 405: "method_not_allowed", 413: "body_too_large"}
        return _problem(request, exc.status_code, codes.get(exc.status_code, "refused"), str(exc.detail))

    @app.exception_handler(KeyError)
    async def missing(request: Request, exc: KeyError) -> JSONResponse:
        if request.url.path == "/v1/comparisons" and request.method == "POST":
            # Nothing was looked up by ID here, so this is a fault in the calculation.
            logger.error("request_crashed", path=request.url.path, error_type=type(exc).__name__)
            return _problem(request, 500, "internal", "The request failed. The log has details.")
        if request.url.path.startswith("/v1/comparisons"):
            return _problem(request, 404, "comparison_not_found", "No stored comparison has that ID.")
        if request.url.path.startswith("/v1/issuers"):
            return _problem(request, 404, "issuer_not_found", "No stored issuer has that CIK.")
        return _problem(request, 404, "run_not_found", "No stored run has that ID.")

    @app.exception_handler(ValueError)
    async def unusable(request: Request, exc: ValueError) -> JSONResponse:
        return _problem(request, 422, "cannot_run", str(exc))

    @app.get("/health")
    async def health() -> Health:
        return Health(language_model=provider.model if provider else None)

    @app.post("/v1/runs")
    async def ask(body: AnalysisRequest) -> RunResponse:
        record, timing = await app.state.service.analyze(body)
        runs.save(record, timing)
        return RunResponse(source="fresh_run", record=record, timing=timing)

    @app.post("/v1/investigations")
    async def investigate(body: InvestigationRequest) -> RunResponse:
        record, timing = await app.state.service.investigate(body)
        runs.save(record, timing)
        return RunResponse(source="fresh_run", record=record, timing=timing)

    @app.get("/v1/runs/{run_id}")
    async def show(run_id: str) -> RunResponse:
        return RunResponse(source="stored_output", record=runs.load(run_id))

    @app.post("/v1/runs/{run_id}/scenarios")
    async def scenario(run_id: str, body: ScenarioRequest) -> RunResponse:
        parent = runs.load(run_id)
        limits = {**parent.request.policy.model_dump(), "max_position_weight": body.max_position_weight}
        child = counterfactual(parent, PolicyConfig(**limits))
        runs.save(child)
        return RunResponse(source="fresh_run", record=child)

    slots = asyncio.Semaphore(2)
    records = ComparisonStore(workspace / "comparisons")
    summaries: dict[str, ComparisonSummary] = {}
    previous: dict[str, RunSummary] = {}

    @app.post(
        "/v1/comparisons",
        response_model=ComparisonResponse,
        responses={429: {"model": Problem}, 403: {"model": Problem}},
    )
    async def compare(body: ComparisonInput, request: Request) -> ComparisonResponse | JSONResponse:
        origin = request.headers.get("origin")
        if request.headers.get("sec-fetch-site") == "cross-site" or (
            origin and origin != str(request.base_url).rstrip("/")
        ):
            return _problem(request, 403, "cross_site", "Only same-origin requests are allowed.")
        if slots.locked():
            return _problem(request, 429, "busy", "Two comparisons are running. Try again shortly.")
        async with slots:
            service: ComparisonService = app.state.comparisons
            req = ComparisonRequest.model_validate(body.model_dump())
            if req.mode == "offline":
                record, timing = await asyncio.to_thread(lambda: asyncio.run(service.compare(req)))
            else:
                record, timing = await service.compare(req)
            return ComparisonResponse(source="fresh_run", record=record, timing=timing)

    @app.get("/v1/comparisons")
    def comparisons(limit: int = Query(20, ge=1, le=100), before: str | None = None) -> list[ComparisonSummary]:
        page = {}
        for key in records.list_ids():
            if key not in summaries:
                r = records.load(key)
                summaries[key] = ComparisonSummary(
                    comparison_id=key,
                    question=r.request.question,
                    as_of=r.request.as_of,
                    issuers=r.intent.issuers,
                    status=r.status,
                    kind=r.conclusion.kind,
                    strength=r.conclusion.strength,
                    headline=r.conclusion.headline,
                    mode=r.mode,
                )
            page[key] = summaries[key]
        return _page(page, limit, before)

    @app.get("/v1/runs")
    def list_runs(limit: int = Query(20, ge=1, le=100), before: str | None = None) -> list[RunSummary]:
        page = {}
        for key in runs.list_ids():
            if key not in previous:
                r = runs.load(key)
                previous[key] = RunSummary(
                    run_id=key,
                    question=r.request.question,
                    as_of=r.request.as_of,
                    status=r.answer.status,
                    kind=r.kind,
                    headline=r.answer.headline,
                )
            page[key] = previous[key]
        return _page(page, limit, before)

    @app.get("/v1/comparisons/{comparison_id}")
    def stored_comparison(comparison_id: str) -> ComparisonResponse:
        return ComparisonResponse(
            source="stored_output", record=records.load(comparison_id), timing=records.timing(comparison_id)
        )

    @app.get("/v1/comparisons/{comparison_id}/report.md", response_class=PlainTextResponse)
    def markdown_report(comparison_id: str) -> Response:
        return Response(to_markdown(records.load(comparison_id)), media_type="text/markdown")

    @app.get("/v1/comparisons/{comparison_id}/report.html", response_class=HTMLResponse)
    def html_report(comparison_id: str) -> Response:
        return HTMLResponse(
            to_html(records.load(comparison_id)),
            headers={"Content-Disposition": f'attachment; filename="{comparison_id}.html"'},
        )

    @app.get("/v1/issuers")
    def companies(as_of: str | None = None) -> list[IssuerSummary]:
        return issuers(app.state.comparisons, resolve_as_of(as_of, ""))

    @app.get("/v1/issuers/{cik}/coverage")
    def metric_coverage(cik: int, as_of: str | None = None) -> MetricCoverage:
        return coverage(app.state.comparisons, str(cik), resolve_as_of(as_of, ""))

    @app.get("/v1/metrics")
    def metrics() -> list[MetricSpec]:
        return list(METRICS.values())

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def workspace_page() -> Response:
        return HTMLResponse((APP / "index.html").read_text(), headers={"Content-Security-Policy": _CSP})

    @app.get("/app/{file}", include_in_schema=False)
    def assets(file: str) -> Response:
        if file not in _ASSETS:
            raise HTTPException(404, "Unknown asset.")
        return Response(
            _ASSETS[file].read_bytes(), media_type="text/css" if file.endswith(".css") else "text/javascript"
        )

    @app.get("/archive", response_class=HTMLResponse, include_in_schema=False)
    async def view() -> Response:
        return HTMLResponse(render_view(workspace))

    return app


def contract() -> str:
    """Return the published API schema. `docs/openapi.json` must match it."""
    return json.dumps(create_app(Path("unused")).openapi(), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    print(contract(), end="")
