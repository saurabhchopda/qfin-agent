"""Challenge a definition without editing the figures or silently changing the eligible cohort."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from decimal import Decimal, localcontext
from typing import Literal

from qfin_agent.comparison.contracts import Challenge, ChallengeTest, ComparisonPlan, Draft, IssuerResult
from qfin_agent.comparison.entities import display_name
from qfin_agent.comparison.ranking import rank
from qfin_agent.financials.contracts import Cell, Node


def _without(series: list[Cell], nodes: dict[str, Node], skip: int) -> Decimal | None:
    """Reaggregate quarterly numerators and denominators separately."""
    if len(series) != 8 or any(not c.node_id for c in series):
        return None
    parts = [nodes[c.node_id] for c in series if c.node_id]
    totals = []
    for offset in (0, 4):
        kept = [p for i, p in enumerate(parts[offset : offset + 4]) if i != skip]
        if kept[0].unit == "USD":
            totals.append(sum((p.value for p in kept), Decimal()))
        elif all(p.op == "divide" and p.unit == "fraction" for p in kept):
            top, bottom = (sum((nodes[p.inputs[i]].value for p in kept), Decimal()) for i in (0, 1))
            if bottom <= 0:
                return None
            totals.append(top / bottom)
        else:
            return None
    before, after = totals
    if parts[0].unit == "USD":
        return after / before - 1 if before > 0 else None
    return (after - before) * 10000


def _sensitivity(plan: ComparisonPlan, draft: Draft) -> list[Challenge]:
    intent = plan.intent
    leader = draft.conclusion.leader
    metric = intent.objective
    if not leader or not metric or intent.goal != "rank_change" or intent.window.quarters != 8:
        return []
    # Hold the external condition fixed. A company whose margin fell overall can
    # still lead after an omission, which is precisely what the test challenges.
    screen = rank(draft.cells, metric, [c for c in intent.conditions if c.metric_id != metric], intent.order)
    eligible = {r.issuer_id for r in screen.rows if r.qualifies}
    series = [c for c in draft.cells if c.metric_id == metric and c.issuer_id in eligible]
    changes = [c for c in series if c.basis == "change"]
    endpoints = [c for c in series if c.basis == "endpoint"]
    found = []
    other = rank(endpoints, metric, [], intent.order, basis="endpoint")
    if other.leader and other.leader != leader:
        found.append(
            Challenge(
                test="endpoint_definition",
                severity="qualifies",
                finding=f"First versus last quarter puts {display_name(other.leader)} ahead.",
                cell_ids=[c.cell_id for c in endpoints],
            )
        )
    breadth = [c for c in series if c.issuer_id == leader and c.basis == "yoy" and c.value is not None]
    decline = any(c.metric_id == metric and c.direction == "down" for c in intent.conditions)
    consistent = sum((c.value < 0 if decline else c.value > 0) for c in breadth if c.value is not None)
    if len(breadth) == 4 and consistent < 3:
        direction = "decline" if decline else "improve"
        found.append(
            Challenge(
                test="same_quarter_breadth",
                severity="qualifies",
                finding=f"{leader} did not {direction} in at least three of the four same-quarter comparisons.",
                cell_ids=[c.cell_id for c in breadth],
            )
        )
    quarters = [c for c in series if c.basis == "quarter"]
    flips = []
    for skip in range(4):
        alternatives = []
        for cell in changes:
            samples = sorted((c for c in quarters if c.issuer_id == cell.issuer_id), key=lambda c: c.end)
            adjusted = _without(samples, draft.nodes, skip)
            if adjusted is None:
                break
            alternatives.append(cell.model_copy(update={"value": adjusted}))
        if len(alternatives) == len(changes):
            alt = rank(alternatives, metric, [], intent.order)
            if alt.leader and alt.leader != leader:
                flips.append(("First", "Second", "Third", "Fourth")[skip] + " pair → " + alt.leader)
    if flips:
        found.append(
            Challenge(
                test="drop_one_quarter",
                severity="qualifies" if len(flips) >= 2 else "informs",
                finding="The lead also changes when we omit matching quarters. " + ", ".join(flips) + ".",
                cell_ids=[c.cell_id for c in quarters],
            )
        )
    return found


def challenge(plan: ComparisonPlan, draft: Draft, results: Mapping[str, IssuerResult]) -> Draft:
    with localcontext(prec=40):
        found = _sensitivity(plan, draft)

    def add(
        test: ChallengeTest,
        text: str,
        cells: Sequence[Cell],
        severity: Literal["informs", "qualifies", "blocks"] = "informs",
    ) -> None:
        if cells:
            found.append(Challenge(test=test, severity=severity, finding=text, cell_ids=[c.cell_id for c in cells]))

    levels = [c for c in draft.cells if c.basis == "ttm"]
    if not levels:
        levels = [c for c in draft.cells if c.basis == "quarter"]
    ends = [w.quarter_ends[-1] for w in plan.windows.values()]
    if ends and (max(ends) - min(ends)).days > 15:
        add("period_skew", f"Reporting endpoints differ by {(max(ends) - min(ends)).days} days.", levels)
    extra = [c for c in draft.cells if "EXTRA_WEEK" in c.flags]
    add(
        "extra_week",
        "A window contains an extra week. Compare growth per week as well.",
        extra,
        "qualifies" if any(c.unit == "fraction" and c.basis == "change" for c in extra) else "informs",
    )
    add(
        "restated_input",
        "Later eligible filings changed a previously reported amount.",
        [c for c in draft.cells if "restated" in c.flags],
    )
    tags: dict[str, set[str]] = {}
    for fact in draft.facts.values():
        tags.setdefault(fact.concept, set()).add(fact.tag)
    differing = sorted(k.replace("_", " ") for k, v in tags.items() if len(v) > 1)
    if differing:
        add("definition_mismatch", "Different source tags were used for " + ", ".join(differing) + ".", levels)
    derived = [
        c
        for c in draft.cells
        if c.basis == "quarter"
        and c.node_id
        and any(n.op == "subtract" and "quarter" in n.label for n in _walk(draft, c.node_id))
    ]
    if derived and not differing:
        add("definition_mismatch", "Some quarterly inputs are differences of cumulative reports.", derived)
    for key, result in sorted(results.items()):
        current = {c.metric_id: c for c in levels if c.issuer_id == key}
        if any(f.code == "newer_release" for f in result.findings):
            add(
                "newer_release",
                f"{key} has a later earnings release outside the periodic statements.",
                list(current.values()),
            )
        net, operating, conversion = (current.get(m) for m in ("net_margin", "operating_margin", "cash_conversion"))
        if net and operating and net.value is not None and operating.value is not None and net.value > operating.value:
            add("non_operating_income", f"{key} net margin exceeds operating margin.", [net, operating], "qualifies")
        if conversion and conversion.value is not None and conversion.value < Decimal("0.8"):
            add(
                "non_operating_income",
                f"{key} has low cash conversion relative to net income.",
                [conversion],
                "qualifies",
            )
    for bridge in draft.bridges:
        related = [
            c
            for c in draft.cells
            if c.issuer_id in {bridge.subject, bridge.baseline}
            and c.metric_id == "operating_margin"
            and c.basis in {"ttm", "change", "ttm_prior"}
        ]
        if not bridge.complete:
            add("unmapped_item", f"{bridge.subject} has other operating lines, not separately mapped.", related)
        if any(abs(r.contribution_bps) > abs(bridge.total_bps) * Decimal("1.5") for r in bridge.rows):
            add("single_source_step", f"A single cost line outweighs the net difference for {bridge.subject}.", related)
    add(
        "denominator",
        "A nonpositive denominator prevents calculation.",
        [c for c in draft.cells if c.gap and c.gap.code == "NOT_MEANINGFUL" and "positive" in c.gap.detail],
        "blocks",
    )
    add(
        "revenue_definition",
        "A different revenue definition reconciles the statement.",
        [c for c in draft.cells if c.gap and c.gap.code == "REVENUE_DEFINITION"],
        "blocks",
    )
    conclusion = draft.conclusion
    alternatives = [
        c.finding for c in found if c.test in {"endpoint_definition", "drop_one_quarter"} and c.severity == "qualifies"
    ]
    if alternatives:
        strength = "partial" if conclusion.strength == "partial" else "definition_dependent"
        conclusion = conclusion.model_copy(
            update={"strength": strength, "detail": "The ranking depends on the definition. " + " ".join(alternatives)}
        )
    elif any(c.severity == "qualifies" for c in found):
        conclusion = conclusion.model_copy(
            update={
                "detail": " ".join(
                    [conclusion.detail, *(c.finding for c in found if c.severity == "qualifies")]
                ).strip()
            }
        )
    return replace(draft, challenges=found, conclusion=conclusion)


def _walk(draft: Draft, key: str) -> list[Node]:
    node = draft.nodes[key]
    return [node, *(n for child in node.inputs for n in _walk(draft, child))]
