"""Search an eligible filing window and check verbatim cost-line movements against its own facts."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence, Set
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from typing import Literal

from qfin_agent.comparison.budget import BudgetExceeded, Share
from qfin_agent.comparison.contracts import Claim, CommentaryResult, LineTask, PassageCard
from qfin_agent.comparison.engine import filing_url
from qfin_agent.financials.contracts import FactRow, FilingRef, PassageRow
from qfin_agent.financials.edgar import PERIODIC
from qfin_agent.financials.panel import FinancialPanel
from qfin_agent.financials.periods import QUARTER, YEAR
from qfin_agent.financials.quality import rounding_unit
from qfin_agent.financials.registry import load_glossary
from qfin_agent.investigation.contracts import Record
from qfin_agent.investigation.tools import _UNSAFE, direction
from qfin_agent.questions import _PERIODS, _SEQUENTIAL, _YEAR_TO_DATE, fiscal_quarters
from qfin_agent.rag.retriever import BM25

_LINES = load_glossary().lines
_PHRASES = {key: re.compile(r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b", re.I) for key, terms in _LINES.items()}
_SEGMENT = re.compile(r"\b(?:segments?|divisions?|business units?|subsidiar(?:y|ies)|regions?|geographic\w*)\b", re.I)
_PATH = re.compile(r"(?<!\w)(?:[A-Za-z]:[\\/]|/\w|\.\.?/|~/|\w+://)|\$\{|\b[A-Z]+_\w+\b")
_BOUNDARY = re.compile(r"(?<!\b[A-Z]\.)(?<!\bInc\.)(?<!\bCo\.)(?<=[.!?])\s+")
_CAUSE = re.compile(r"\b(?:due (?:primarily |largely |mainly )?to|driven (?:primarily )?by|because|reflecting)\b", re.I)
_MOVEMENT = re.compile(
    r"\b(?:increase[ds]?|decrease[ds]?|decline[ds]?|rose|grew|fell|dropped|higher|lower|growth)\b", re.I
)
_SCALE = {"": 1, "thousand": 1000, "million": 10**6, "billion": 10**9}
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_AMOUNT = re.compile(
    rf"\$\s*(?P<usd>{_NUMBER})(?:\s*(?P<scale>thousand|million|billion))?\b"
    rf"|(?P<pct>{_NUMBER})\s*(?:%|percent\b)"
)
_CHANGE_PREFIX = re.compile(
    r"\b(?:increased|decreased|declined|grew|rose|fell|dropped|increase of|decrease of|decline of|growth of|"
    r"higher|lower|up|down|by|or)(?: approximately)?$"
)
_DATE = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december) "
    r"\d{1,2},? 20\d\d\b|\b20\d\d-\d\d-\d\d\b"
)
_TIME = (
    rf"(?:(?:in|for|during) )?(?:the )?(?:(?:first|second|third|fourth) )?"
    rf"(?:{_YEAR_TO_DATE}|{'|'.join(_PERIODS.values())}|year|20\d\d)(?: ended)?(?: (?:date|20\d\d))?"
)
_OWNER = re.compile(
    rf"(?:{_TIME},? )?(?:the )?(?:(?:increase|decrease|decline|growth) in )?"
    r"(?:our )?(?:total |consolidated )?"
)
_SUBJECT = re.compile(
    rf"(?: (?:expenses?|spending|costs?|expenditures?))?(?: {_TIME})?,? "
    r"(?:(?:(?:has|have) )?(?:increased|decreased|declined|grew|rose|fell|dropped)|was|were|is|are)\b"
)


class PassageChoice(Record):
    action: Literal["cite", "withdraw"]
    passage_id: str | None = None


@dataclass(frozen=True)
class Hit:
    passage: PassageRow
    filing: FilingRef
    score: float


@dataclass(frozen=True)
class Reconciliation:
    status: Literal["reconciled", "directional", "conflicts"]
    sentence: str
    matches: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()


def _safe(passage: PassageRow) -> bool:
    text = " ".join([passage.passage_id, *passage.headings, passage.text])
    return (
        len(passage.text) <= 1500
        and bool(re.fullmatch(r"[\w.#@-]+", passage.passage_id))
        and not (_UNSAFE.search(text) or _PATH.search(text))
    )


def _segment(passage: PassageRow) -> bool:
    return bool(_SEGMENT.search(" ".join([*passage.headings, _BOUNDARY.split(passage.text, 1)[0]])))


def search(
    passages: Sequence[PassageRow], line: str, filings: Sequence[FilingRef], *, scoped: bool, exclude: Set[str]
) -> list[Hit]:
    """Fit BM25 only on the eligible pool. The task already names one reviewed line."""
    if line not in _LINES or len({f.cik for f in filings}) != 1:
        return []
    refs = {f.accession: f for f in filings if f.form in PERIODIC}
    pool = [
        p
        for p in passages
        if p.accession in refs and p.passage_id not in exclude and _safe(p) and not (scoped and _segment(p))
    ]
    index = BM25([" ".join([*p.headings, p.text]) for p in pool])
    query = " ".join(_LINES[line]) + " increased decreased driven by primarily due to"
    scores = index.scores(query)
    hits: dict[str, Hit] = {}
    for i in sorted(range(len(pool)), key=lambda i: (-scores[i], pool[i].passage_id)):
        p = pool[i]
        if p.accession in hits or not (
            _PHRASES[line].search(p.text) or any(map(_PHRASES[line].search, p.headings[-1:]))
        ):
            continue
        hits[p.accession] = Hit(p, refs[p.accession], float(scores[i]))
        if len(hits) == 4:
            break
    return list(hits.values())


def _months(row: FactRow) -> int:
    if not row.start:
        return 0
    days = (row.end - row.start).days + 1
    if days in QUARTER:
        return 3
    if days in YEAR:
        return 12
    return 6 if 165 <= days <= 200 else 9 if 250 <= days <= 295 else 0


def _pair(panel: FinancialPanel, ref: FilingRef, line: str, context: str) -> tuple[FactRow, FactRow] | None:
    """Choose duration before looking at values. A different vintage cannot corroborate this filing."""
    spans = {m for m, pattern in _PERIODS.items() if re.search(rf"\b(?:{pattern})\b", context)}
    if re.search(r"\b(?:year ended|fy ?20\d\d)\b", context):
        spans.add(12)
    ytd = re.search(rf"\b(?:{_YEAR_TO_DATE})\b", context)
    if len(spans) > 1 or re.search(rf"\b(?:{_SEQUENTIAL}|respectively|three and|3 and)\b", context):
        return None
    rows = [
        v.row
        for versions in panel.series[line].spans.values()
        for v in versions
        if v.row.accession == ref.accession and not v.conflict and _months(v.row)
    ]
    current = [r for r in rows if r.end == ref.period_end]
    if not current:
        return None
    cumulative = max(map(_months, current))
    fiscal_end = panel.entity.fiscal_year_end
    if len(fiscal_end) == 4 and fiscal_end.isdigit():
        cumulative = (ref.period_end.month - int(fiscal_end[:2])) % 12 or 12
    months = next(iter(spans), cumulative if ytd else 12 if ref.form.startswith("10-K") else 3)
    if (ytd and months != cumulative) or (months == 12 and not ref.form.startswith("10-K")):
        return None
    quarters = fiscal_quarters(context)
    if quarters and quarters != {cumulative // 3}:
        return None
    now = [r for r in current if _months(r) == months]
    prior = [r for r in rows if _months(r) == months and (ref.period_end - r.end).days in YEAR]
    if len(now) != 1 or len(prior) != 1 or now[0].tag != prior[0].tag:
        return None
    if not now[0].start or not prior[0].start or (now[0].start - prior[0].start).days not in YEAR:
        return None
    return now[0], prior[0]


def _dates_match(context: str, end: date, prior: date) -> bool:
    def formats(day: date) -> set[str]:
        return {day.isoformat(), f"{day:%B} {day.day} {day.year}".lower()}

    dates = {s.replace(",", "") for s in _DATE.findall(context)}
    if dates and (dates - formats(end) - formats(prior) or dates.isdisjoint(formats(end))):
        return False
    years = [int(y) for y in re.findall(r"(?<![\d$])\b(20\d\d)\b", context)]
    if not years:
        return True
    if end.year not in years or set(years) - {end.year, prior.year}:
        return False
    if len(years) == 2 and years[0] != years[1]:
        # "from last year to this year" runs in the opposite order to "compared with".
        chronological = bool(re.search(r"\bfrom\b[^$]*?20\d\d\b to\b", context))
        return years[0] == (prior.year if chronological else end.year)
    return True


def _numbers(subject: str, current: Decimal, prior: Decimal) -> tuple[list[str], list[str]]:
    """Test the displayed interval against the range allowed by rounding both inputs."""
    matches: list[str] = []
    conflicts: list[str] = []
    half = rounding_unit(current, prior) / 2
    delta = abs(current - prior)
    seen: set[str] = set()
    for amount in _AMOUNT.finditer(subject):
        before = subject[: amount.start()].rstrip()
        value = Decimal((amount["usd"] or amount["pct"]).replace(",", ""))
        scale = _SCALE[amount["scale"] or ""]
        tolerance = Decimal(1).scaleb(int(value.as_tuple().exponent)) * scale / 2
        if before.endswith(("-", "+", "\u2212", "(")):
            conflicts.append("ambiguous sign")
            continue
        if amount["pct"]:
            kind = "percentage"
            if prior <= half or not _CHANGE_PREFIX.search(before):
                conflicts.append(kind)
                continue
            adjustment = half if current > prior else -half
            low = max(Decimal(), delta - 2 * half) * 100 / (prior + adjustment)
            high = (delta + 2 * half) * 100 / (prior - adjustment)
        elif re.search(r"\b(?:to|was|were|totaled|reached|at)\s*$", before):
            kind = "current amount"
            low, high = current - half, current + half
        elif re.search(r"\b(?:from|compared (?:to|with))\s*$", before):
            kind = "prior amount"
            low, high = prior - half, prior + half
        elif _CHANGE_PREFIX.search(before):
            kind = "change"
            low, high = delta - 2 * half, delta + 2 * half
        else:
            conflicts.append("unverified amount")
            continue
        if kind in seen or not low - tolerance <= value * scale <= high + tolerance:
            conflicts.append(kind)
        else:
            matches.append(kind)
        seen.add(kind)
    remainder = _AMOUNT.sub(" ", subject)
    remainder = _DATE.sub(" ", remainder)
    remainder = re.sub(r"\b(?:20\d\d|q[1-4]|(?:3|6|9|12)[- ]months?)\b", "", remainder)
    if re.search(r"[\d$%]|\b(?:percent|million|billion|thousand|bps|points?)\b", remainder):
        conflicts.append("unverified number")
    return matches, conflicts


def _check(sentence: str, passage: PassageRow, line: str, panel: FinancialPanel, ref: FilingRef) -> Reconciliation:
    def reject(issue: str) -> Reconciliation:
        return Reconciliation("conflicts", sentence, conflicts=(issue,))

    subject, *causes = _CAUSE.split(sentence.lower(), 1)
    if _segment(passage) or _SEGMENT.search(sentence):
        return reject("segment scope")
    normalized = _DATE.sub("date", subject).lstrip("• ")
    match = _PHRASES[line].search(normalized)
    if not match or not _OWNER.fullmatch(normalized[: match.start()]):
        return reject("line scope")
    tail = normalized[match.end() :]
    if (
        not _SUBJECT.match(tail)
        or re.search(
            r"\b(?:ratio|margin|share|sales|revenues?|per unit|adjusted|headcount|last year|while|whereas)\b|;", tail
        )
        or len(_MOVEMENT.findall(subject)) != 1
    ):
        return reject("line scope")
    movement = direction(normalized)
    if not movement or re.search(
        r"\b(?:if|unless|would|denied|false|incorrect|outlook|forecast|not|never|neither)\b|n['\u2019]t\b",
        sentence.lower(),
    ):
        return reject("uncertain movement")
    context = " ".join([*passage.headings[-1:], subject]).lower()
    pair = _pair(panel, ref, line, context)
    if not pair or not all(_dates_match(s, pair[0].end, pair[1].end) for s in (context, subject)):
        return reject("unverified period or facts")
    current, prior = pair[0].value, pair[1].value
    if movement != ("up" if current > prior else "down" if current < prior else "flat"):
        return reject("direction")
    with localcontext(prec=40):
        matches, conflicts = _numbers(subject, current, prior)
    if causes and re.search(r"[\d$%]", causes[0]):
        conflicts.append("unverified driver amount")
    return Reconciliation(
        "conflicts" if conflicts else "reconciled" if matches else "directional",
        sentence,
        tuple(matches),
        tuple(conflicts),
    )


def _priority(result: Reconciliation) -> tuple[int, bool]:
    return ("reconciled", "directional", "conflicts").index(result.status), not _CAUSE.search(result.sentence)


def reconcile(passage: PassageRow, line: str, panel: FinancialPanel) -> Reconciliation:
    ref = next((f for f in panel.filings if f.accession == passage.accession and f.form in PERIODIC), None)
    if not ref or not _safe(passage) or line not in _PHRASES:
        return Reconciliation("conflicts", "", conflicts=("ineligible passage",))
    candidates = [
        _check(s, passage, line, panel, ref)
        for s in _BOUNDARY.split(passage.text.strip())
        if s.endswith(".") and _PHRASES[line].search(s) and _MOVEMENT.search(s)
    ]
    return min(candidates, key=_priority, default=Reconciliation("conflicts", "", conflicts=("no line movement",)))


async def research_line(
    task: LineTask, share: Share, panel: FinancialPanel, passages: Sequence[PassageRow]
) -> CommentaryResult:
    """One search and one bounded choice. Corrections belong to the workflow."""
    share.node, share.issuer_id = "commentary", task.issuer_id
    try:
        if task.issuer_id != panel.entity.issuer_id or task.task_id != f"{task.issuer_id}.{task.line}":
            return CommentaryResult(task, None, [], "Invalid commentary assignment.")
        if time.perf_counter() >= share.budget.deadline - 5:
            raise BudgetExceeded("Commentary deadline reached.")
        refs = [f for f in panel.filings if f.accession in task.accessions]
        share.tool("disclosure", "scoped_search" if task.scoped else "search", [f.accession for f in refs])
        hits = search(passages, task.line, refs, scoped=task.scoped, exclude=task.exclude)
        candidates = {
            hit.passage.passage_id: (hit, result)
            for hit in hits
            if (result := reconcile(hit.passage, task.line, panel)).sentence
        }
        if not candidates:
            error = "No management commentary is stored for these periods." if not passages else "No eligible movement."
            return CommentaryResult(task, None, [], error)
        best = min(candidates, key=lambda key: _priority(candidates[key][1]))
        default = PassageChoice(action="cite", passage_id=best)
        if not share.tools:
            raise BudgetExceeded("Tool budget exhausted.")
        payload: dict[str, object] = {
            "issuer": task.issuer_id,
            "line": task.line,
            "task": "Cite one direct historical company-wide explanation or withdraw.",
            "passages": [
                {"passage_id": key, "headings": hit.passage.headings, "sentence": result.sentence}
                for key, (hit, result) in candidates.items()
            ],
        }
        choice = await share.decide("disclosure", PassageChoice, payload, default)
        if time.perf_counter() >= share.budget.deadline - 5:
            raise BudgetExceeded("Commentary deadline reached.")
        if choice.action == "withdraw":
            share.tool("disclosure", "withdraw", [])
            return CommentaryResult(task, None, [], "Commentary withdrawn.")
        key = choice.passage_id
        if key is None or key not in candidates:
            share.fallback("disclosure", "Passage outside search results.")
            key = best
        share.tool("disclosure", "cite", [key])
        hit, result = candidates[key]
        p, ref = hit.passage, hit.filing
        card = PassageCard(
            passage_id=key,
            issuer_id=task.issuer_id,
            accession=ref.accession,
            form=ref.form,
            period_end=ref.period_end,
            headings=p.headings,
            text=p.text,
            available_at=ref.available_at,
            url=filing_url(ref),
        )
        claim = Claim(
            claim_id=task.task_id,
            kind="commentary",
            text=result.sentence,
            issuer_ids=[task.issuer_id],
            cell_ids=[],
            passage_ids=[key],
            status="supported"
            if result.status == "reconciled"
            else "related"
            if result.status == "directional"
            else "withdrawn",
        )
        return CommentaryResult(task, claim, [card], ", ".join(result.conflicts))
    except BudgetExceeded as exc:
        share.fallback("disclosure", str(exc))
        return CommentaryResult(task, None, [], str(exc))
    except Exception as exc:
        share.fallback("disclosure", type(exc).__name__)
        return CommentaryResult(task, None, [], type(exc).__name__)
