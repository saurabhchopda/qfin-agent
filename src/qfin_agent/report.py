"""Render a run record as Markdown or as the self-contained analyst page."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from importlib.resources import files

from pydantic import BaseModel, ConfigDict

from qfin_agent.evidence.models import DocumentCard
from qfin_agent.investigation.contracts import Investigation
from qfin_agent.margins import MarginComparison
from qfin_agent.runs import RunRecord

_PLAIN_URL = re.compile(r"https://[A-Za-z0-9._~/%-]+")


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


def _link(card: DocumentCard) -> str:
    """Link the title to the original when its address is plain enough to be safe in Markdown."""
    url = next((u for u in card.source_urls if _PLAIN_URL.fullmatch(u)), None)
    title = card.title.replace("[", "(").replace("]", ")")
    return f"[{title}]({url})" if url else title


def _calculation(c: MarginComparison) -> list[str]:
    mixed_scales = len({o.scale for o in c.operands}) > 1
    rows = [
        (
            o.concept.replace("_", " ").capitalize(),
            f"{o.value:,} \u00d7 {o.scale:,}" if mixed_scales else f"{o.value:,}",
            f"{o.months} months ended {o.period_end}",
            o.doc_id,
        )
        for o in c.operands
    ]
    unit = c.operands[0].currency
    if not mixed_scales:
        unit += f", scale {c.operands[0].scale:,}"
    return [
        *_table(["Source cell", f"Value ({unit})", "Period", "Document"], rows),
        f"`{c.formula}` = **{c.change_bps:+.2f} bps**",
        "",
    ]


def _plain(value: str) -> str:
    """Keep source prose as text, including Markdown link and image syntax."""
    text = value.replace("\n", " ").replace("\r", " ").replace("<", "&lt;")
    return re.sub(r"([\\`*\[\]~])", r"\\\1", text)


def _investigation(x: Investigation, warnings: list[str]) -> list[str]:
    modes = {
        "offline": "Offline rules",
        "scripted": "Scripted provider",
        "live": "Live model",
        "fallback": "Model fallback",
    }
    out = [f"### Investigation · {modes[x.mode]}", ""]
    sources = {s.evidence_id: s for s in x.sources}
    numbers: dict[str, int] = {}

    def cite(ids: list[str]) -> str:
        refs = [str(numbers.setdefault(key, len(numbers) + 1)) if key in sources else "missing" for key in ids]
        return f" [{', '.join(refs)}]" if refs else ""

    for claim in x.claims:
        if claim.claim_id in x.accepted_ids:
            label = "Premise rejected" if claim.rejects_premise else claim.kind.capitalize()
            out.append(f"- **{label}.** {_plain(claim.assertion)}{cite(claim.evidence_ids)}")
    if x.contrary_ids:
        out.append(f"- **Contrary evidence.**{cite(x.contrary_ids)}")
    out.extend(f"- **Unresolved.** {_plain(s)}" for s in x.unresolved)
    out.extend(f"- {_plain(s)}" for s in dict.fromkeys([*warnings, *x.limitations]))
    if x.objections:
        out.extend(["", "### Review", ""])
        for objection in x.objections:
            revision = next((r for r in x.revisions if r.claim_id == objection.claim_id), None)
            result = "Unresolved"
            if revision and revision.replacement_id in x.accepted_ids:
                result = "Revised and verified"
            elif revision and not revision.replacement_id:
                result = "Withdrawn"
            out.append(f"- **{result}.** {_plain(objection.requirement)}")
    if numbers:
        rows = [(n, _plain(key), _plain(sources[key].locator), _plain(sources[key].text)) for key, n in numbers.items()]
        out.extend(["", *_table(["#", "Evidence ID", "Location", "Source"], rows)])
    return [*out, ""]


def to_markdown(run: RunRecord) -> str:
    """Return the full answer as Markdown, in the order an analyst checks it."""
    out = [f"**{_plain(run.answer.headline)}**", "", _plain(run.answer.detail), ""]
    if run.answer.options:
        out += [*(f"- {_plain(o)}" for o in run.answer.options), ""]
    if run.investigation:
        out += _investigation(run.investigation, run.warnings)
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
    if run.narrative and not run.investigation:
        out += ["### What management said", "", _cell(run.narrative.summary), ""]
        out += [f"> {_cell(p.text)}\n>\n> *Scope: {p.scope}. {p.title}.*\n" for p in run.narrative.passages]
    if run.evidence:
        rows = [
            (_link(e), f"{e.published_at:%Y-%m-%d %H:%M}Z", f"{e.available_at:%Y-%m-%d %H:%M}Z", e.availability_basis)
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
    x = run.investigation
    if not x or any(c.metric == "volatility" and c.claim_id in x.accepted_ids for c in x.claims):
        f = run.forecast
        value = f.annualized_volatility_pct
        estimate = f"{value:.1f}% annualized" if value is not None else "unavailable"
        out += ["### Five-session volatility", "", f"{estimate}. {_cell(f.reason)}", ""]
        if f.illustration:
            out += ["Hypothetical account holding only this stock and cash, not the portfolio above.", ""]
            out += _table(
                ["Weight in stock", "Account volatility"],
                [(_pct(i.stock_weight), f"{i.annualized_volatility_pct:.1f}%") for i in f.illustration],
            )
            out += [f"Model `{f.model_version}`. {_cell(f.caveat)}", ""]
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
