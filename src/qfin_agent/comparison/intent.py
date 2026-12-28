"""Closed grammar. A metric phrase does not authorize dropping its qualifiers."""

import json
import re
from collections.abc import Sequence
from datetime import UTC, date, datetime, time
from typing import Literal

from qfin_agent.comparison.contracts import ComparisonIntent, ComparisonRequest, Condition, Unsupported, Window
from qfin_agent.comparison.entities import identifiers, resolve
from qfin_agent.data.sessions import NEW_YORK
from qfin_agent.financials.contracts import Entity
from qfin_agent.financials.registry import METRICS, ROOT, Glossary

_DATE = re.compile(r"\b(?:as of|looking back to)\s+(\d{4}-\d\d-\d\d)\b", re.I)
_JOIN = re.compile(r"\b(?:while|despite|and also|among (?:those|companies) (?:that|who))\b")
_UP = re.compile(r"\b(?:rais\w*|increas\w*|ris(?:e|ing)|rose|higher|grew|grow(?:ing|th)?|improv\w*|expan\w*|up)\b")
_DOWN = re.compile(r"\b(?:fell|falling|lower|declin\w*|decreas\w*|cut|reduc\w*|down|drop\w*)\b")
_EXPLAIN = re.compile(r"\b(?:explain\w*|why|drove|drivers?|reasons?|commentary|management|attribut\w*|bridge)\b")
_CHANGE = re.compile(r"\b(?:gains?|gain(?:ed|ing)|growth|changes?|changed|widened|improvement|increases?)\b")
_RANK = re.compile(
    r"\b(?:highest|largest|most|least|biggest|greatest|lowest|stronger|best|worst|rank|ranked|leader|leads?|fastest|"
    r"smallest|better|higher|lower)\b"
)
_PERIOD = re.compile(
    r"\b(?:(?:4|four|8|eight) (?:comparable |aligned )?quarters|(?:latest|last|most recent) quarter|fiscal year|ttm)\b|"
    r"trailing twelve months"
)
_FALLBACK = ["capital_expenditure", "capex_intensity", "operating_margin", "free_cash_flow_margin"]
_NEUTRAL = frozenset(
    """\
a about across against aligned also among an and answer any apart are as at basis best better between biggest
both break by can challenge challenged challenges change changed changes comment commentary companies company
comparable comparative compare compared comparing comparison conclusion consolidated contradict contradicts
corporate cost counter counterevidence currently cut cutting data declined decrease decreased decreasing despite
details did differ difference differences different do does down drive driver drivers drove during each
efficiency eight end ending evidence expanded expansion explain explainable explains explanation fall falling
fastest fell figures financial first fiscal for four from gain gained gains give greatest grew grow growing
growth had has have high higher highest historical history how i if improve improved improvement improvements
improving in increase increased increases increasing is it its judgement judgment largest last latest lead
leader leads least led less level levels look low lower lowest management me months more most of on only or over
past performance period periods please previous prior quarter quarterly quarters raise raised raises raising
rank ranked ranking ranks readings reason reasons recent reduced reducing replay report result results rise
risen rising rose s same second separately show side smallest sources stronger strongest structure structures
supports table tell than that the their them these they this time to total trailing trend trends ttm twelve
undermine undermines up us using versus vs was weakens weaker were what which while who whose why widened window
made much grown fast many times line assessment speaks shows windows with worst would year you your yoy
""".split()  # noqa: SIM905
)


def resolve_as_of(value: str | None, question: str) -> datetime:
    match = _DATE.search(question)
    if not value and match:
        value = match[1]
    if not value:
        return datetime.now(UTC)
    if re.fullmatch(r"\d{4}-\d\d-\d\d", value):
        return datetime.combine(date.fromisoformat(value), time.max, NEW_YORK).astimezone(UTC)
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("Use a date or a timestamp with a UTC offset.")
    return result.astimezone(UTC)


def _phrase(text: str, phrase: str) -> re.Match[str] | None:
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text)


def _window(text: str) -> Window | None:
    """Read a stated period. None means the period is not supported."""
    if re.search(r"\b(?:previous|prior) quarter\b", text):
        return None
    count = re.search(
        r"\b(?:last|past|latest|previous|over)\s+(?:the\s+)?(\w+)\s+(?:comparable |aligned )?quarters?\b", text
    )
    if count and count[1] not in {"4", "four", "8", "eight", "latest", "last", "recent"}:
        return None
    if re.search(r"\b(?:latest|last|most recent) quarter\b", text):
        return Window(kind="latest_quarter", quarters=4)
    if "fiscal year" in text:
        return Window(kind="fiscal_year")
    if re.search(r"\b(?:4|four) (?:comparable )?quarters\b|\bttm\b|trailing twelve months", text):
        return Window(kind="ttm", quarters=4)
    return Window()


def _phrases(text: str, glossary: Glossary) -> tuple[list[tuple[int, str]], str]:
    phrases = [(p, k) for k, items in glossary.metrics.items() for p in items]
    found = []
    rest = text
    for phrase, key in sorted(phrases, key=lambda item: -len(item[0])):
        while match := _phrase(rest, phrase):
            found.append((match.start(), key))
            rest = rest[: match.start()] + " " * len(phrase) + rest[match.end() :]
    if m := _phrase(rest, "margins"):
        found.extend([(m.start(), "gross_margin"), (m.end(), "operating_margin")])
        rest = rest.replace("margins", " ")
    return sorted(found), rest


def interpret(request: ComparisonRequest, entities: Sequence[Entity], glossary: Glossary) -> ComparisonIntent:
    raw = " ".join(request.question.replace("\u2019", "'").split())
    named = resolve(raw, entities)
    by_key = {e.issuer_id: e for e in entities}
    selected = {e.issuer_id for e in entities if any(i.upper() in identifiers(e) for i in request.issuers)}
    ids = sorted(selected or named.matches)

    def clarify(reason: str, options: list[str] | None = None) -> ComparisonIntent:
        return ComparisonIntent(
            status="clarify",
            issuers=ids,
            metrics=[],
            goal="describe",
            message=reason,
            reading=reason,
            options=options or [],
        )

    def refuse(term: str, reason: str, alternatives: list[str] | None = None) -> ComparisonIntent:
        unsupported = Unsupported(term=term, reason=reason, measurable=alternatives or [])
        return ComparisonIntent(
            status="unsupported",
            issuers=ids,
            metrics=[],
            goal="describe",
            unsupported=[unsupported],
            message=reason,
            reading=f"{term} — {reason}",
            options=unsupported.measurable,
        )

    for key in request.issuers:
        if not any(key.upper() in identifiers(e) for e in entities):
            return clarify(f"No stored issuer matches {key}.", sorted(by_key))
    if named.ambiguities or (selected and set(named.matches) - selected):
        return clarify("Company names are ambiguous or conflict with the selection.", sorted(by_key))
    text = _DATE.sub(" ", named.remove(raw)).lower()
    text = re.sub(r"[-\u2013\u2014]", " ", text)
    for group, members in json.loads((ROOT / "peers.json").read_text("utf-8")).items():
        if _phrase(text, group):
            if set(members) - by_key.keys() or (selected and set(members) - selected):
                return clarify("The peer group conflicts with available companies.", sorted(by_key))
            ids = sorted(set(ids) | set(members))
            text = text.replace(group, " ")
    for day in _DATE.findall(raw):
        if day != str(request.as_of.astimezone(NEW_YORK).date()) and not (
            request.as_of.time() == time.min and day == str(request.as_of.date())
        ):
            return clarify("The date in the question differs from the selected New York date.")
    financial = [i for i in ids if by_key[i].template == "financial"]
    if financial:
        return refuse(
            ", ".join(financial),
            "Financial institutions require different measures. Other companies: "
            + (", ".join(i for i in ids if i not in financial) or "none")
            + ".",
        )
    for term, rule in glossary.unsupported.items():
        if _phrase(text.replace("sell through their average stock", " ") if term == "sell" else text, term):
            return refuse(term, rule.reason, rule.measurable)
    if named.unknown_companies:
        return clarify(f"Unknown company or term {named.unknown_companies[0]}.", sorted(by_key))
    if not 2 <= len(ids) <= 5:
        return clarify("Choose two to five companies. For one company use ask.", sorted(by_key))
    window = _window(text)
    if request.window:
        # A selection can settle an unsupported period, but cannot replace one that was understood.
        if window and _PERIOD.search(text) and window.kind != request.window.kind:
            return clarify("The period in the question differs from the selected window. Change one of them.")
        window = request.window
    if window is None:
        return clarify("Choose a supported reporting window.", ["two_ttm", "ttm", "latest_quarter", "fiscal_year"])
    phrases, rest = _phrases(text, glossary)
    if window.kind == "latest_quarter":
        rest = re.sub(r"\b(?:versus|vs|compared (?:with|to)) a year ago\b", " ", rest)
    if "generate from operations" in text:
        rest = rest.replace("how much cash", " ")
    metrics = list(dict.fromkeys(k for _, k in phrases))
    theme = next((k for k in glossary.themes if _phrase(text, k.replace("_", " "))), None)
    if theme:
        rest = rest.replace(theme.replace("_", " "), " ")
        metrics = list(dict.fromkeys([*glossary.themes[theme], *metrics]))
    if request.metrics:
        if set(request.metrics) - METRICS.keys():
            return refuse("metric", "Unknown metric. Choose a registered formula.", list(METRICS))
        if set(metrics) - set(request.metrics):
            return clarify("The requested metrics conflict with the selection.", list(METRICS))
        metrics = list(dict.fromkeys([*metrics, *request.metrics]))
    if not metrics:
        return clarify("Which measures should be compared?", list(METRICS))
    # A suffix is as material as a prefix. Reject remaining unreviewed content on either side.
    for word in re.findall(r"[\w]+", rest):
        if word not in _NEUTRAL and word not in {"4", "8"}:
            return refuse(word, f"Cannot account for “{word}” in the consolidated measures.", _FALLBACK)
    join = _JOIN.search(text)
    objective_text = text[: join.start()] if join else text
    conditions = []
    if join:
        constraint = text[join.end() :]
        targets = {k for pos, k in phrases if pos >= join.end()}
        up, down = bool(_UP.search(constraint) or "spending more" in constraint), bool(_DOWN.search(constraint))
        if len(targets) != 1 or up == down:
            return clarify("Specify one measure and one direction for the condition.", metrics)
        conditions.append(Condition(metric_id=next(iter(targets)), direction="up" if up else "down"))
    goal: Literal["rank_change", "rank_level", "explain_difference", "describe"] = "describe"
    # Comparative adjectives specify ordering. The noun "growth" still requires a change.
    change_text = re.sub(r"\b(?:higher|lower)\b", " ", objective_text)
    changed = bool(_CHANGE.search(change_text) or _UP.search(change_text) or _DOWN.search(change_text))
    if _RANK.search(objective_text) or join or theme == "operating_efficiency":
        if not theme and len({k for pos, k in phrases if pos < len(objective_text)}) > 1:
            return clarify("Choose one ranking objective or compare levels without ranking.", metrics)
        goal = "rank_change" if changed else "rank_level"
    elif _EXPLAIN.search(text) or "break down" in text:
        goal = "explain_difference"
    objective = metrics[0] if goal.startswith("rank") and not theme else None
    if objective and join and not any(pos < join.start() for pos, _ in phrases):
        return clarify("Which measure should be ranked?", metrics)
    order: Literal["min", "max"] = (
        "min" if re.search(r"\b(lowest|least|lower|smallest|worst)\b", objective_text) else "max"
    )
    if objective and goal == "rank_change" and _DOWN.search(change_text):
        if _UP.search(change_text):
            return clarify("Specify whether to rank increases or decreases.", metrics)
        # The largest decline is the smallest signed change. A rise cannot win a decline screen.
        order = "max" if re.search(r"\b(?:least|smallest)\b", objective_text) else "min"
        conditions.insert(0, Condition(metric_id=objective, direction="down"))
    elif objective and goal == "rank_change" and re.search(r"\bimprov(?:ed|ement|ing)\b", objective_text):
        conditions.insert(0, Condition(metric_id=objective, direction="up"))
    scope = {
        "two_ttm": "latest four quarters versus the preceding four",
        "ttm": "trailing four quarters versus prior four",
        "fiscal_year": "latest fiscal year versus the previous year",
        "latest_quarter": "latest quarter year over year",
    }
    reading = f"{', '.join(ids)} · {goal.replace('_', ' ')} · " + ", ".join(METRICS[m].label for m in metrics)
    reading += f" · {scope[window.kind]}"
    if theme == "operating_efficiency":
        reading += " · rank margin levels and revenue growth separately. R&D intensity is context only."
    for c in conditions:
        reading += f" · {METRICS[c.metric_id].label} {c.direction}"
    if _DATE.search(raw):
        reading += f" · as of {request.as_of.isoformat()}"
    return ComparisonIntent(
        status="ok",
        issuers=ids,
        metrics=metrics,
        goal=goal,
        objective=objective,
        theme=theme,
        order=order,
        conditions=conditions,
        window=window,
        reading=reading,
        wants_explanation=bool(_EXPLAIN.search(text) or "break down" in text or join),
    )
