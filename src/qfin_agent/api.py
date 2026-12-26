"""Local HTTP interface to the service the CLI uses.

It has no login, so it binds to this machine by default and answers only local host names.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable, MutableMapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import structlog
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware

from qfin_agent import __version__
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
        yield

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
    async def missing(request: Request, _exc: KeyError) -> JSONResponse:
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

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def view() -> Response:
        return HTMLResponse(render_view(workspace))

    return app


def contract() -> str:
    """Return the published API schema. `docs/openapi.json` must match it."""
    return json.dumps(create_app(Path("unused")).openapi(), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    print(contract(), end="")
