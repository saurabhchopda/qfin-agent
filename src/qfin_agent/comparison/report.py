"""Build a portable report without scripts or requests to third parties."""

import base64
import hashlib
import json
import re

from qfin_agent.comparison.contracts import ComparisonRecord
from qfin_agent.evidence.bundle import BUNDLE
from qfin_agent.financials.registry import METRICS

APP = BUNDLE / "app"


def _hash(value: str) -> str:
    return base64.b64encode(hashlib.sha256(value.encode()).digest()).decode()


def to_html(record: ComparisonRecord) -> str:
    css = (APP / "app.css").read_text("utf-8")
    modules = ["table.js", "trace.js", "charts.js", "report.js"]
    script = "\n".join(
        re.sub(r"^import .*?;$|^export ", "", (APP / name).read_text("utf-8"), flags=re.M) for name in modules
    )
    formulas = {k: v.formula for k, v in METRICS.items()}
    data = record.model_dump_json().replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    script += f"\nrenderComparison(document.querySelector('main'),{data},{json.dumps(formulas)});"
    policy = (
        f"default-src 'none'; script-src 'sha256-{_hash(script)}'; style-src 'sha256-{_hash(css)}'; "
        "base-uri 'none'; form-action 'none'"
    )
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>QFin · {record.comparison_id}</title><style>{css}</style></head>"
        '<body><header><div class="bar"><span class="brand">QFin</span>Comparative research</div></header>'
        f"<main></main><script>{script}</script></body></html>"
    )


def _plain(text: str) -> str:
    return re.sub(r"([\\`\[\]<>|*_#])", r"\\\1", " ".join(text.split()))


def to_markdown(record: ComparisonRecord) -> str:
    from qfin_agent.comparison.ranking import display

    outcome = record.conclusion
    lines = [
        f"# {_plain(outcome.headline)}",
        "",
        _plain(outcome.detail),
        "",
        f"**{record.status}** · {outcome.strength or outcome.kind} · as of {record.request.as_of.isoformat()}",
        "",
        "## Interpretation",
        _plain(record.intent.reading),
    ]
    cells = {c.cell_id: c for c in record.cells}
    for table in record.rankings:
        lines.extend(
            ["", "## Ranking", table.definition, "", "| Company | Rank | Value | Eligibility |", "|---|---:|---:|---|"]
        )
        for row in table.rows:
            cell = cells.get(row.cell_id or "")
            value = (
                display(cell.value, cell.unit, signed=cell.basis in {"change", "yoy"})
                if cell and cell.value is not None
                else "—"
            )
            lines.append(f"| {row.issuer_id} | {row.position or '—'} | {value} | {row.reason} |")
    if record.windows:
        lines.extend(["", "## Calendars"])
        for w in record.windows:
            ends = ", ".join(f"{d} ({weeks} weeks)" for d, weeks in zip(w.quarter_ends, w.weeks, strict=True))
            lines.append(f"- {w.issuer_id} · {ends} · {w.skew_days} days from the common anchor.")
            if w.newer_quarter_excluded:
                lines.append(f"  Excluded newer quarter ending {w.newer_quarter_excluded} to align periods.")
    gaps = []
    if record.cells:
        lines.extend(
            ["", "## Measures", "", "| Company | Measure | Period end | Basis | Value |", "|---|---|---|---|---:|"]
        )
        for c in record.cells:
            if c.basis in {"yoy", "quarter"} and record.intent.window.kind != "latest_quarter":
                continue
            label = METRICS[c.metric_id].label
            if "five_point" in c.flags:
                label += " (five-point average)"
            elif "two_point" in c.flags:
                label += " (two-point average)"
            if c.gap:
                gaps.append(f"{c.issuer_id} {label} ({c.basis}) · {c.gap.code} · {c.gap.detail}")
            value = (
                display(c.value, c.unit, signed=c.basis in {"change", "endpoint", "yoy"})
                if c.value is not None
                else "—"
            )
            lines.append(f"| {c.issuer_id} | {label} | {c.end} | {c.basis.replace('_', ' ')} | {value} |")
            for flag in c.flags:
                if flag.startswith("per_week_growth:"):
                    weekly = record.nodes[flag.split(":", 1)[1]]
                    value = display(weekly.value, weekly.unit, signed=True)
                    lines.append(f"| {c.issuer_id} | {label} | {c.end} | Growth per week ({c.basis}) | {value} |")
    labels = {"cost_of_revenue": "Gross margin effect", "selling_general_administrative": "SG&A effect"}
    for b in record.bridges:
        baseline = "the previous four quarters" if b.kind == "over_time" else b.baseline
        lines.extend(["", f"## Operating margin · {b.subject} versus {baseline}", ""])
        for item in b.rows:
            line = labels.get(item.line, item.line.replace("_", " "))
            lines.append(f"- {line} · {display(item.contribution_bps, 'bps', signed=True)}")
        lines.extend(
            [
                f"- Other operating lines · {display(b.other_bps, 'bps', signed=True)}",
                f"- Total · {display(b.total_bps, 'bps', signed=True)}",
            ]
        )
    if record.claims:
        lines.extend(["", "## Management commentary"])
        for claim in record.claims:
            if claim.status == "withdrawn" or not claim.passage_ids:
                continue
            p = record.passages[claim.passage_ids[0]]
            heading = "Reconciled" if claim.status == "supported" else "Related commentary, scope unverified"
            period = "year" if p.form.startswith("10-K") else "quarter"
            lines.append(
                f"- {heading} · {p.issuer_id} · {period} ended {p.period_end} · {p.accession} · “{_plain(claim.text)}”"
            )
    if record.challenges:
        lines.extend(["", "## What challenges this conclusion"])
        lines.extend(f"- {c.finding}" for c in record.challenges)
    gaps.extend(f"{f.issuer_id} · {f.code} · {f.detail}" for f in record.failures)
    gaps.extend(record.limitations)
    if gaps:
        lines.extend(["", "## Gaps and limitations", *(f"- {_plain(g)}" for g in dict.fromkeys(gaps))])
    sources = {(f.issuer_id, f.form, f.accession, f.url) for f in record.facts.values()}
    sources.update({(f.issuer_id, f.form, f.accession, f.url) for f in record.passages.values()})
    if sources:
        lines.extend(["", "## Sources"])
        lines.extend(f"- {k} {form} [{acc}]({url})" for k, form, acc, url in sorted(sources))
    v = record.versions
    lines.extend(
        [
            "",
            "## Versions",
            f"QFin {v.code} · {v.graph} · {v.concepts} · {v.metrics} · {v.availability_rule} · {v.parser}",
            record.comparison_id,
        ]
    )
    return "\n".join(lines) + "\n"
