"""Render a run record as Markdown or as the self-contained analyst page."""

from __future__ import annotations

import json
from collections.abc import Sequence
from importlib.resources import files

from pydantic import BaseModel, ConfigDict

from qfin_agent.margins import MarginComparison
from qfin_agent.runs import RunRecord


class ViewEntry(BaseModel):
    """One selectable run in the analyst page."""

    model_config = ConfigDict(frozen=True)

    group: str
    label: str
    run_id: str


def _pct(weight: float | None) -> str:
    return "none" if weight is None else f"{weight:.0%}" if round(weight, 4) * 100 % 1 == 0 else f"{weight:.2%}"


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").replace("<", "&lt;")


def _table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return [*lines, *("| " + " | ".join(_cell(c) for c in row) + " |" for row in rows), ""]


def _calculation(c: MarginComparison) -> list[str]:
    rows = [
        (o.role.replace("_", " "), f"{o.value:,}", f"{o.months} months ended {o.period_end}", o.doc_id)
        for o in c.operands
    ]
    unit = f"{c.operands[0].currency}, scale {c.operands[0].scale:,}"
    return [
        *_table(["Source cell", f"Value ({unit})", "Period", "Document"], rows),
        f"`{c.formula}` = **{c.change_bps:+.2f} bps**",
        "",
    ]


def to_markdown(run: RunRecord) -> str:
    """Return the full answer as Markdown, in the order an analyst checks it."""
    out = [f"**{_cell(run.answer.headline)}**", "", _cell(run.answer.detail), ""]
    if run.answer.options:
        out += [*(f"- {_cell(o)}" for o in run.answer.options), ""]
    if run.comparison:
        out += ["### Calculation", "", *_calculation(run.comparison)]
    if run.competing:
        rows = [
            (f"{c.months} months", f"{c.prior_ratio:.4%}", f"{c.current_ratio:.4%}", f"{c.change_bps:+.2f}")
            for c in ([run.comparison] if run.comparison else []) + run.competing
        ]
        out += ["### Same filing, other period", "", *_table(["Period", "Year earlier", "Now", "Change, bps"], rows)]
    if run.bridge:
        steps = [(s.label, f"{s.contribution_bps:+.2f}") for s in run.bridge.steps]
        steps.append(("Total", f"{run.bridge.total_bps:+.2f}"))
        out += ["### Bridge", "", "Arithmetic only. It does not say why.", ""]
        out += _table(["Line", "Contribution, bps"], steps)
    if run.narrative:
        out += ["### What management said", "", _cell(run.narrative.summary), ""]
        out += [f"> {_cell(p.text)}\n>\n> *Scope: {p.scope}. {p.title}.*\n" for p in run.narrative.passages]
    if run.evidence:
        rows = [
            (e.title, f"{e.published_at:%Y-%m-%d %H:%M}Z", f"{e.available_at:%Y-%m-%d %H:%M}Z", e.availability_basis)
            for e in run.evidence
        ]
        out += [f"### What was available at {run.request.as_of:%Y-%m-%d %H:%M}Z", ""]
        out += _table(["Document", "Published", "First usable", "How we know"], rows)
    if run.policy:
        p = run.policy
        out += [f"### Exposure: {p.decision.value.replace('_', ' ')}", ""]
        weights = (p.current_weight, p.proposed_weight, p.approved_weight)
        out += _table(["Current", "Proposed", "Approved", "Filled"], [(*(_pct(w) for w in weights), "no order placed")])
        out += _table(["Rule", "Result", "Detail"], [(c.rule_id, c.status, c.message) for c in p.checks])
        out += [f"Changed: `{c.field}` {_pct(c.before)} to {_pct(c.after)}.\n" for c in run.changed_rules]
    f = run.forecast
    estimate = f"{f.annualized_volatility_pct:.1f}% annualized" if f.annualized_volatility_pct else "unavailable"
    out += ["### Five-session volatility", "", f"{estimate}. {_cell(f.reason)}", ""]
    out += [f"Run `{run.run_id}` · policy `{run.versions.policy}` · code `{run.versions.code}`", ""]
    return "\n".join(out)


def to_html(entries: Sequence[ViewEntry], runs: Sequence[RunRecord]) -> str:
    """Embed runs in the page as data. The page writes them with textContent only."""
    payload = json.dumps(
        {
            "entries": [e.model_dump() for e in entries],
            "runs": {r.run_id: r.model_dump(mode="json") for r in runs},
        },
        ensure_ascii=True,
        separators=(",", ":"),
    )
    safe = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = (files("qfin_agent") / "bundled" / "view.html").read_text("utf-8")
    return template.replace("__RUN_DATA__", safe)
