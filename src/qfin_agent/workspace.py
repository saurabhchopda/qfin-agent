"""Open the local evidence store and render stored runs."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

from qfin_agent.evidence import EvidenceStore
from qfin_agent.evidence.bundle import BUNDLE, load_bundle
from qfin_agent.forecast.estimator import VolatilityForecaster
from qfin_agent.forecast.registry import Activation, ModelRegistry
from qfin_agent.llm import ChatProvider
from qfin_agent.report import ViewEntry, to_html
from qfin_agent.runs import InvestigationRequest, RunStore
from qfin_agent.service import AnalystService, counterfactual


def open_store(workspace: Path) -> EvidenceStore:
    workspace.mkdir(parents=True, exist_ok=True)
    return load_bundle(EvidenceStore(workspace / "evidence.sqlite"))


def open_registry(workspace: Path) -> ModelRegistry:
    """Use the workspace's own model folder, copied from the package the first time."""
    folder = workspace / "models"
    if not folder.exists():
        shutil.copytree(Path(str(BUNDLE / "models")), folder)
    return ModelRegistry(folder)


def open_service(workspace: Path, provider: ChatProvider | None = None) -> AnalystService:
    """Build the one service that every interface uses."""
    forecaster = VolatilityForecaster(open_registry(workspace))
    return AnalystService(open_store(workspace), provider=provider, forecaster=forecaster)


def rollback(workspace: Path, version: str, reason: str) -> Activation:
    """Put an earlier model back in service from now on. Past as-of times keep the model they had."""
    activation = Activation(version=version, available_at=datetime.now(UTC), basis="observed", reason=reason)
    open_registry(workspace).activate(activation)
    return activation


async def reproduce(service: AnalystService, runs: RunStore, run_id: str) -> bool:
    """Recompute a stored run from its request and compare every field. Evidence and model come from the stores."""
    stored = runs.load(run_id)
    if stored.request.commentary == "model":
        raise ValueError("Runs with model commentary cannot be recomputed exactly.")
    if stored.parent_run_id:
        return counterfactual(runs.load(stored.parent_run_id), stored.request.policy) == stored
    if isinstance(stored.request, InvestigationRequest):
        if stored.request.mode == "model":
            raise ValueError(
                "Model investigations support stored playback with show. Use investigate for fresh inference."
            )
        fresh, _ = await service.investigate(stored.request)
    else:
        fresh, _ = await service.analyze(stored.request)
    return fresh == stored


def render_view(workspace: Path) -> str:
    """Render every stored run. Child runs appear under their parent."""
    store = RunStore(workspace / "runs")
    runs = [store.load(run_id) for run_id in store.list_ids()]
    entries = [
        ViewEntry(
            group=r.interpretation.issuer.name if r.interpretation.issuer else "Unresolved",
            label=f"{r.request.as_of:%Y-%m-%d %H:%M}Z",
            run_id=r.run_id,
        )
        for r in sorted(runs, key=lambda r: (r.request.as_of, r.run_id))
        if r.parent_run_id is None
    ]
    return to_html(entries, runs)


def write_view(workspace: Path) -> Path:
    page = workspace / "index.html"
    page.write_text(render_view(workspace), "utf-8")
    return page
