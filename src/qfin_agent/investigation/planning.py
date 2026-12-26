"""Translate analyst intent to a closed catalogue of possible assignments."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from qfin_agent.evidence import EvidenceView
from qfin_agent.investigation.contracts import Task
from qfin_agent.margins import MarginError
from qfin_agent.questions import _PERIODS, _SEQUENTIAL, _YEAR_TO_DATE, Interpretation, _has, fiscal_quarters, interpret
from qfin_agent.runs import Answer, AnswerStatus
from qfin_agent.service import _resolve_period, _unanswered

_RESEARCH = r"r\s*(?:&|and)\s*d|research (?:and|&) development"
_MARKET = r"(?:share |stock )?prices?|last close|closing|volatility|market data|news"
_SEGMENT = r"segment|products|services|division|business unit"


@dataclass
class Plan:
    interpretation: Interpretation
    tasks: list[Task] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    refusal: Answer | None = None


def research_terms(question: str) -> list[str]:
    """Expose only a closed vocabulary of intent cues, never free text or user-supplied amounts."""
    terms = (
        r"explain|why|how|cause[ds]?|management|drivers?|challenge|check|compare|reconcile|bridge|"
        r"quarterly|quarter|months?|ytd|consolidated|higher|lower|margin|improve[d]?|decline[d]?|"
        r"rise|rose|fall|fell|flat|unchanged|operating|income|gross|sales|expenses?|research|"
        r"development|r&d|spending|prices?|close|volatility|news|and|also|or|did|not"
    )
    return re.findall(rf"\b(?:{terms})\b", question.casefold())


def _premise(text: str) -> str | None:
    """Look near the spending noun. Income and margin verbs describe different propositions."""
    match = re.search(_RESEARCH, text)
    if not match:
        return None
    before = text[: match.start()].split()[-3:]
    after = re.split(r"[.,?;]|\b(?:caus\w+|drove|explain\w+|led)\b", text[match.end() :])[0].split()[:5]
    context = " ".join(before + after)
    if _has(r"not|never|no", context):
        return None
    up = _has(r"higher|grew|increas\w*|rising|rose|growth|more", context)
    down = _has(r"lower|fell|fall\w*|reduc\w*|decreas\w*|declin\w*|less|cuts?|cutting|drop\w*", context)
    if up != down:
        return "up" if up else "down"
    return "flat" if _has("flat|unchanged", context) else None


def _spans(text: str) -> list[int]:
    hits = [(m.start(), months) for months, pat in _PERIODS.items() if (m := re.search(rf"\b(?:{pat})\b", text))]
    if fiscal_quarters(text):
        hits = [(i, n) for i, n in hits if n != 12]
    return [n for _, n in sorted(hits)]


def propose(question: str, initial: Interpretation, view: EvidenceView | None, last_session: date | None) -> Plan:
    plan = Plan(initial)
    text = " ".join(question.lower().replace("\u2011", "-").split())
    market, research = _has(_MARKET, text), _has(_RESEARCH, text)
    spans = _spans(re.sub(_YEAR_TO_DATE, " ", text))
    ytd = _has(_YEAR_TO_DATE, text)
    conflict = (
        len(fiscal_quarters(text)) > 1
        or len(set(re.findall(r"\b(?:fy ?)?(20\d\d)\b", text))) > 1
        or (len(spans) + ytd > 1 and _has("or|either", text))
    )
    if view and conflict:
        plan.refusal = Answer(
            status=AnswerStatus.CLARIFY,
            code="ambiguous_period",
            headline="Which period do you mean?",
            detail="Specify a single fiscal endpoint.",
        )
        return plan
    if view and _has(_SEGMENT, text) and not _has("company|consolidated|overall", text):
        plan.refusal = Answer(
            status=AnswerStatus.ABSTAIN,
            code="unsupported_scope",
            headline="Only consolidated margins are available.",
            detail="Specify company-wide scope.",
        )
        return plan
    if view and initial.metric and len(spans) + ytd > 1:
        # Keep the legacy single-period interpretation strict. Only investigations can fan out.
        primary = re.sub(_YEAR_TO_DATE, " ", text)
        for other in spans[1:]:
            primary = re.sub(rf"\b(?:{_PERIODS[other]})\b", " ", primary)
        plan.interpretation = interpret(primary, [view.issuer], view.issuer.issuer_id)
    if plan.interpretation.metric and _has(
        r"what (?:pushed|drove|explains|accounts for|led to|caused|contributed to)|"
        r"drivers?|attribution|reason(?:s)?|break down|trace|explanation|how come",
        text,
    ):
        plan.interpretation = plan.interpretation.model_copy(update={"wants_explanation": True})
    intent = plan.interpretation
    standalone = (market or research) and not intent.metric and intent.status == "unsupported"
    if view is None or (intent.status != "ok" and not standalone) or _has(_SEQUENTIAL, text):
        clarify = intent.status == "clarify"
        plan.refusal = Answer(
            status=AnswerStatus.CLARIFY if clarify else AnswerStatus.ABSTAIN,
            code="ambiguous_question" if clarify else "unsupported_question",
            headline="Please clarify the question." if clarify else "This comparison is unavailable.",
            detail=intent.message,
            options=intent.options,
        )
        return plan

    if standalone and research:
        # The filing endpoint is needed to scope the disclosure search, even without a ratio request.
        intent = interpret(f"{question} operating margin", [view.issuer], view.issuer.issuer_id)
    if intent.metric:
        lengths: list[int | None] = list(spans)
        if ytd or not spans:
            lengths.append(None)
        resolved: set[tuple[int, date]] = set()
        for index, length in enumerate(lengths):
            part = intent.model_copy(update={"months": length, "year_to_date": ytd and length is None})
            try:
                months, end = _resolve_period(view, part)
            except MarginError as exc:
                if not index:
                    plan.refusal = _unanswered(exc, view, part)
                    if plan.refusal.status == AnswerStatus.CLARIFY:
                        return plan
                plan.unresolved.append(exc.reason)
                continue
            if (months, end) in resolved:
                continue
            resolved.add((months, end))
            task_id = f"{intent.metric}-{months}m"
            if not standalone:
                base = Task(
                    task_id=task_id,
                    role="statements",
                    purpose="comparison",
                    metric=intent.metric,
                    months=months,
                    period_end=end,
                )
                plan.tasks.append(base)
                if intent.wants_explanation or _has("bridge|reconcile|attribution|breakdown", text):
                    if intent.metric == "operating_margin":
                        plan.tasks.append(
                            base.model_copy(
                                update={"task_id": f"bridge-{months}m", "purpose": "bridge", "depends_on": [task_id]}
                            )
                        )
                    if not index and intent.wants_explanation:
                        plan.tasks.append(
                            base.model_copy(
                                update={
                                    "task_id": f"cause-{months}m",
                                    "role": "disclosure",
                                    "purpose": "cause",
                                    "depends_on": [task_id],
                                }
                            )
                        )
            if research and not index:
                plan.tasks.append(
                    Task.model_validate(
                        dict(
                            task_id=f"research-{months}m",
                            role="disclosure",
                            purpose="premise",
                            metric="research_and_development",
                            months=months,
                            period_end=end,
                            premise=_premise(text),
                        )
                    )
                )
    if market:
        for metric, pattern in (("close", r"prices?|last close|closing|market data"), ("volatility", "volatility")):
            if _has(pattern, text):
                plan.tasks.append(
                    Task(
                        task_id=metric,
                        role="market",
                        purpose="market",
                        metric=metric,
                        months=0,
                        period_end=last_session or view.as_of.date(),
                    )
                )
        if _has("news", text):
            plan.unresolved.append("No archived news feed is available for this snapshot.")
    if standalone and plan.tasks:
        plan.interpretation = plan.interpretation.model_copy(update={"status": "ok", "message": ""})
    return plan
