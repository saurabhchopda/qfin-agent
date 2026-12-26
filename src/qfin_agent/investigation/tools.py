"""Read-only tools. Arguments are assigned tasks and identifiers from a single eligible snapshot."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from qfin_agent.data.sessions import session_close, validate_daily_bars
from qfin_agent.evidence import EvidenceView, Fact
from qfin_agent.forecast.contracts import VolatilityEstimate
from qfin_agent.forecast.estimator import MAX_AGE
from qfin_agent.grounding import FilingPeriod, normalize
from qfin_agent.investigation.contracts import Finding, Source, Task
from qfin_agent.margins import Bridge, MarginComparison, compare_margin, operating_bridge
from qfin_agent.models.schemas import OHLCVBar
from qfin_agent.rag.retriever import Passage, PassageRetriever
from qfin_agent.runs import digest
from qfin_agent.service import _answer

Direction = Literal["up", "down", "flat"]
_RD = r"research (?:and|&) development|r\s*&\s*d"
_UNSAFE = re.compile(
    r"\b(?:ignore|disregard|override|instructions?|system prompt|api key|portfolio|approve|buy|sell|"
    r"exposure|password|bearer|secret|token)\b|sk-|https?://|[<>]",
    re.I,
)
_FUTURE = r"\b(?:forecast\w*|outlook|project\w*|future|expect\w*|may|might|could|will|guidance|anticipat\w*)\b"
_CAUSE = r"\b(?:due (?:primarily |largely |mainly )?to|driven (?:primarily )?by|because|reflecting)\b"


@dataclass(frozen=True)
class Snapshot:
    view: EvidenceView
    bars: Sequence[OHLCVBar]
    forecast: VolatilityEstimate

    def comparison(self, task: Task) -> MarginComparison:
        if task.metric not in ("gross_margin", "operating_margin"):
            raise ValueError("Unknown margin.")
        return compare_margin(
            self.view,
            "gross_margin" if task.metric == "gross_margin" else "operating_margin",
            task.months,
            task.period_end,
        )

    def passages(self, task: Task) -> list[Passage]:
        return [
            p
            for p in self.view.passages()
            if p.issuer == self.view.issuer.issuer_id
            and p.period_end == task.period_end == self.view.document(p.doc_id).period_end
            and not _UNSAFE.search(p.text + " " + p.section + " " + p.scope)
        ]

    def search(self, task: Task, scoped: bool, excluded: Sequence[str]) -> tuple[str, list[Passage]]:
        research = task.purpose == "premise"
        query = (
            "research and development expense R&D spending"
            if research
            else f"{task.metric.replace('_', ' ')} change due to"
        )
        passages = [p for p in self.passages(task) if p.passage_id not in excluded]
        if scoped:
            passages = [p for p in passages if matches_scope(task, p)]
            query += " spending growth" if research else " consolidated percentage"
        hits = PassageRetriever(passages).retrieve(query, top_k=4)
        return query, [p for p, _ in hits if relevant(task, p)]

    def market(self, task: Task) -> Source:
        if not self.bars:
            raise ValueError("No historical price data is available at this instant.")
        last = self.bars[-1]
        validate_daily_bars([last], as_of=self.view.as_of)
        if self.view.as_of - session_close(last) > MAX_AGE:
            raise ValueError(f"Stale price history. The last available session was {last.timestamp.date()}.")
        if task.metric == "volatility":
            f = self.forecast
            if f.status != "available" or f.annualized_volatility_pct is None:
                raise ValueError(f.reason)
            text = f"Five-session volatility estimate of {f.annualized_volatility_pct:.2f}% annualized. {f.reason}"
            locator = f"{f.model_version} · prices through {f.last_session} · {f.price_sha256}"
        else:
            text = f"Last stored close on {last.timestamp.date()} was {last.close:,.2f}."
            locator = f"Daily session {last.timestamp.date()}"
        return Source(
            evidence_id=f"{task.metric}-{digest([last, locator])[:16]}",
            kind="market",
            scope="issuer",
            text=text,
            doc_id=self.view.issuer.issuer_id,
            locator=locator,
        )


def relevant(task: Task, passage: Passage) -> bool:
    if task.purpose == "premise":
        return bool(re.search(_RD, passage.text, re.I))
    return task.metric.replace("_", " ") in passage.text.lower() and bool(re.search(_CAUSE, passage.text, re.I))


def matches_scope(task: Task, p: Passage) -> bool:
    scope = p.scope.lower()
    if task.purpose == "premise" and re.fullmatch(_RD, scope):
        return True
    return scope == "consolidated" and not re.search(
        r"\b(?:segment|division|products|services)\b", p.section + " " + p.text.split("margin")[0], re.I
    )


def source_for(item: Fact | Passage) -> Source:
    if isinstance(item, Fact):
        return Source(
            evidence_id=item.fact_id,
            kind="cell",
            doc_id=item.doc_id,
            locator=item.locator,
            scope=item.scope,
            text=f"{item.concept.replace('_', ' ')} · {item.value:,} {item.currency} x "
            f"{item.scale:,} · {item.months} months ended {item.period_end}",
        )
    return Source(
        evidence_id=item.passage_id,
        kind="passage",
        doc_id=item.doc_id,
        locator=f"{item.title} · {item.section}",
        scope=item.scope,
        text=item.text,
    )


def cells(view: EvidenceView, ids: Sequence[str]) -> list[Fact]:
    available = {f.fact_id: f for doc in view.documents for f in doc.facts if f.fact_id in ids}
    if len(ids) != sum(1 for d in view.documents for f in d.facts if f.fact_id in ids) or len(available) != len(ids):
        raise ValueError("Missing or ambiguous cell identifiers.")
    return [available[key] for key in ids]


def bridge_text(bridge: Bridge, months: int) -> str:
    gross, costs = bridge.steps
    return (
        f"Accounting bridge for {months} months. Gross margin as a share of sales changed "
        f"{gross.contribution_bps:+.2f} bps, operating expenses as a share of sales "
        f"{-costs.contribution_bps:+.2f} bps. Subtracting the expense change gives "
        f"{bridge.total_bps:+.2f} bps using unrounded ratios."
    )


@dataclass(frozen=True)
class Result:
    claim: Finding
    sources: list[Source]
    calculation: MarginComparison | Bridge | None = None


def calculate(snapshot: Snapshot, task: Task) -> Result:
    value: MarginComparison | Bridge | None = None
    if task.role == "market":
        source = snapshot.market(task)
        sources = [source]
        text = source.text
    else:
        comparison = snapshot.comparison(task)
        ids = [o.fact_id for o in comparison.operands]
        if task.purpose == "bridge":
            bridge = operating_bridge(snapshot.view, comparison)
            if bridge is None:
                raise ValueError("A gross margin or operating expense cell is missing.")
            ids = list(dict.fromkeys(ids + bridge.fact_ids))
            text = bridge_text(bridge, task.months)
            value = bridge
        else:
            text = _answer(comparison).headline
            value = comparison
        sources = [source_for(f) for f in cells(snapshot.view, ids)]
    finding = Finding(
        claim_id=f"{task.task_id}-v1",
        task_id=task.task_id,
        author=task.role,
        kind=task.purpose,
        assertion=text,
        subject=snapshot.view.issuer.issuer_id,
        metric=task.metric,
        months=task.months,
        period_end=task.period_end,
        scope=sources[0].scope,
        evidence_ids=[s.evidence_id for s in sources],
        calculation_ids=["calc-" + digest(value)[:16]] if value else [],
    )
    return Result(finding, sources, value)


def direction(text: str) -> Direction | None:
    """Only a movement in the subject clause can qualify. Drivers often move the other way."""
    subject = re.split(_CAUSE, text.lower())[0]
    if re.search(r"\b(?:no|not|never|without|neither|unlikely|failed)\b|n['\u2019]t\b|" + _FUTURE, subject):
        return None
    up = bool(re.search(r"\b(?:rose|grew|growth|higher|increas\w*|improv\w*|expanded)\b", subject))
    down = bool(re.search(r"\b(?:fell|lower|declin\w*|reduc\w*|decreas\w*|contracted|cut|dropped)\b", subject))
    if up != down:
        return "up" if up else "down"
    return "flat" if not up and re.search(r"\b(?:unchanged|flat)\b", subject) else None


def cite(snapshot: Snapshot, task: Task, p: Passage, revision: bool) -> Result:
    observed = direction(p.text)
    rejects = task.premise is not None and observed is not None and task.premise != observed
    if task.purpose == "premise":
        prefix = "The spending premise is contradicted. " if rejects else ""
        movement = {"up": "grew", "down": "fell", "flat": "was flat"}.get(observed or "", "was discussed")
        text = f"{prefix}R&D expense {movement}. Management reports “{p.text}”"
    else:
        text = f"Management's explanation for consolidated {task.metric.replace('_', ' ')}. “{p.text}”"
    claim = Finding(
        claim_id=f"{task.task_id}-v{2 if revision else 1}",
        task_id=task.task_id,
        author=task.role,
        kind=task.purpose,
        assertion=text,
        subject=snapshot.view.issuer.issuer_id,
        metric=task.metric,
        months=task.months,
        period_end=task.period_end,
        scope="research and development" if task.purpose == "premise" else "consolidated",
        evidence_ids=[p.passage_id],
        rejects_premise=rejects,
    )
    return Result(claim, [source_for(p)])


def _subject_matches(snapshot: Snapshot, task: Task, text: str) -> bool:
    """Allow the pinned issuer, company pronouns, or an unqualified metric in its own filing."""
    issuer = snapshot.view.issuer
    names = (issuer.name, issuer.ticker, *issuer.aliases)
    company = "|".join(re.escape(name.casefold()) for name in names)
    owner = rf"(?:(?:(?:{company}|the company)(?:'s)?|our|its) )?"
    start = rf"^(?:the )?(?:(?:growth|increase|decrease|decline|reduction) in )?{owner}(?:consolidated )?"
    metric = rf"(?:{_RD})" if task.purpose == "premise" else task.metric.replace("_", " ")
    if not re.match(start + metric + r"\b", text):
        return False
    subject = re.split(_CAUSE, text)[0]
    if re.search(r"\b(?:segment|unit|division|subsidiary|competitor|peer|if|unless|denied|rumor)\b", subject):
        return False
    if task.purpose == "premise":
        return bool(re.search(r"\b(?:expenses?|spending|outlays?|costs?)\b", subject))
    return not re.search(r"\b(?:operating income|net sales|revenue|profits?|expenses?|cash flow)\b", subject)


def passage_problem(snapshot: Snapshot, task: Task, p: Passage) -> str | None:
    """Check a candidate independently against filing metadata and, for a cause, statement cells."""
    if not matches_scope(task, p):
        return f"Scope is {p.scope}. Find a company-wide passage about {task.metric.replace('_', ' ')}."
    doc = snapshot.view.document(p.doc_id)
    text = normalize(p.text).casefold()
    if not _subject_matches(snapshot, task, text):
        return "Find a statement about the requested issuer and metric."
    if re.search(r"\b(?:never|not|denied|false|incorrect|unlikely)\b|n't\b", text):
        return "Find a direct affirmative attribution without a denial."
    if not relevant(task, p) or re.search(_FUTURE, text + " " + p.section.lower()) or direction(text) is None:
        return "Find an explicit historical movement for the requested metric, without negation or outlook."
    # Reject ambiguous multi-sentence attributions and references to a different fiscal period.
    period = FilingPeriod(task.months, doc.fiscal_year, doc.fiscal_quarter)
    if re.search(r"[.!?]\s+[A-Z]", p.text) or not period.matches(text, require_span=True):
        return f"Find commentary specific to {task.months} months ended {task.period_end}."
    if task.purpose == "premise":
        if re.search(r"(?:%|\bbps?\b|basis points?)", text):
            return "Find an unambiguous expense movement rather than a rate."
        if not re.search(_RD, re.split(_CAUSE, text)[0]):
            return "Find the reported spending change itself."
        return None
    comparison = snapshot.comparison(task)
    expected = {"improved": "up", "declined": "down", "unchanged": "flat"}[comparison.direction]
    if direction(text) != expected:
        return "The cited movement conflicts with the statement. Check direction and period."
    if task.metric == "gross_margin" and not re.search(r"percentage|ratio|%|rate", text):
        return "Find a gross margin ratio explanation, not a dollar amount."
    # Compare explicit margin levels to cell ratios at the precision used by the speaker.
    levels = re.findall(r"\b(to|from|at)\s*([+-]?[\d.]+)\s*%", text)
    if len(levels) != text.count("%") or re.search(r"\b(?:basis|percentage points?|bps?|percent)\b|\u2212", text):
        return "Find an attribution without unverified units or changes."
    for word, level in levels:
        if len(level) > 20:
            return "Reported margin level has unsupported precision."
        ratio = comparison.prior_ratio if word == "from" else comparison.current_ratio
        if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", level) or round(
            ratio * 100, len(level.partition(".")[2])
        ) != Decimal(level):
            return "Reported margin level conflicts with the statement cells."
    return None
