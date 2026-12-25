"""Open the local evidence store and render stored runs."""

from __future__ import annotations

from pathlib import Path

from qfin_agent.evidence import EvidenceStore
from qfin_agent.evidence.bundle import load_bundle
from qfin_agent.report import ViewEntry, to_html
from qfin_agent.runs import RunStore
from qfin_agent.service import AnalystService


def open_store(workspace: Path) -> EvidenceStore:
    workspace.mkdir(parents=True, exist_ok=True)
    return load_bundle(EvidenceStore(workspace / "evidence.sqlite"))


def open_service(workspace: Path) -> AnalystService:
    return AnalystService(open_store(workspace))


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
