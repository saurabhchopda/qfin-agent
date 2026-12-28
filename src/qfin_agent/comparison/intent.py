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
_RISE = re.compile(r"\b(?:rais\w*|increas\w*|ris(?:e|es|ing)|rose|gain\w*|expan\w*|widened|improv\w*)\b")
_HIGH = r"(?:highest|largest|most|biggest|greatest|strongest|stronger|best|better|higher|fastest|faster)"
_LOW = r"(?:lowest|least|lower|smallest|weakest|weaker|worst|slowest|slower)"
_RANK = re.compile(rf"\b(?:{_HIGH}|{_LOW}|rank|ranked|leader|leads?)\b")
_SWEEP = re.compile(rf"\b(?:from )?(?:({_HIGH}) to {_LOW}|({_LOW}) to {_HIGH})\b")
_COUNTED = r"(?:(?:last|past|latest|previous|prior|preceding|trailing) )?"
_PERIODS = {
    "latest_quarter": re.compile(r"\b(?:latest|last|most recent) quarter\b"),
    "fiscal_year": re.compile(r"\b(?:(?:latest|last|most recent) )?(?<!prior )(?<!previous )fiscal year\b"),
    "ttm": re.compile(
        rf"\b(?:{_COUNTED}(?:4|four) (?:comparable |aligned )?quarters|ttm|"
        r"(?:trailing|last|past|latest) twelve months)\b"
    ),
    "two_ttm": re.compile(rf"\b{_COUNTED}(?:8|eight) (?:comparable |aligned )?quarters\b"),
}
# Removed company names leave several spaces, so this only matches a company compared with itself.
_OWN_PAST = re.compile(
    r"\bthan(?: (?:in|the|a|its|their|it|they|was|were|had|last|latest|prior|previous|past|this|fiscal))*"
    r" (?:years?|quarters?|months?)\b"
)
_FALLBACK = ["capital_expenditure", "capex_intensity", "operating_margin", "free_cash_flow_margin"]
_NEUTRAL = frozenset(
    """\
a about across against aligned also among an and answer any apart are as at basis best better between biggest
both break by can challenge challenged challenges change changed changes comment commentary companies company
comparable comparative compare compared comparing comparison conclusion consolidated contradict contradicts
corporate cost counter counterevidence currently cut cutting data decline declined declines declining decrease
decreased decreasing despite details did differ difference differences different do does down drive driver
drivers drop dropped drops drove during each efficiency eight end ending evidence expanded expansion explain
explainable explains explanation fall falling falls faster fastest fell figures financial first fiscal for
four from gain gained gains give greatest grew grow growing growth had has have high higher highest historical
history how i if improve improved improvement improvements improving in increase increased increases
increasing is it its judgement judgment largest last latest lead leader leads least led less level levels look
low lower lowest management me months more most of on only or over past performance period periods please
previous prior quarter quarterly quarters raise raised raises raising rank ranked ranking ranks readings
reason reasons recent reduced reducing replay report result results rise risen rising rose s same second
separately show side slower slowest smallest sources stronger strongest structure structures supports table
tell than that the their them these they this time to total trailing trend trends ttm twelve undermine
undermines up us using versus vs was weakens weaker were what which while who whose why widened window made
much grown fast many times line assessment speaks shows windows with worst would year you your yoy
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


def _window(text: str) -> tuple[str | None, bool]:
    """Return the stated period, if any, and whether every period in the text was understood."""
    found = []
    for kind, pattern in _PERIODS.items():
        text, count = pattern.subn(" ", text)
        found.extend([kind] * bool(count))
    if "latest_quarter" in found:
        text = re.sub(r"\b(?:versus|vs|compared (?:with|to)) a year ago\b", " ", text)
    text = re.sub(r"\b(?:year over year|yoy)\b", " ", text)
    clear = len(found) < 2 and not re.search(r"\b(?:quarters?|months?|years?)\b", text)
    return (found[0] if found else None), clear


def _order(
    text: str, objective: str
) -> tuple[Literal["rank_change", "rank_level"], Literal["min", "max"], Condition | None] | str:
    """Read direction, size and change separately. Return a question when they do not determine a ranking."""
    text = text.replace("most recent", " ")
    sweep = _SWEEP.search(text)
    if sweep:
        text = _SWEEP.sub(sweep[1] or sweep[2], text)
    high, low = (bool(re.search(rf"\b{words}\b", text)) for words in (_HIGH, _LOW))
    if high and low:
        return "Choose either the highest or the lowest."
    order: Literal["min", "max"] = "min" if low else "max"
    # Comparative adjectives specify ordering. The noun "growth" still requires a change.
    text = re.sub(r"\b(?:higher|lower)\b", " ", text)
    up, down = bool(_UP.search(text)), bool(_DOWN.search(text))
    rise = bool(_RISE.search(text))
    if down:
        if up or rise:
            return "Specify whether to rank increases or decreases."
        # The largest decline is the smallest signed change. A rise cannot win a decline screen.
        small = low and "worst" not in text
        return "rank_change", "max" if small else "min", Condition(metric_id=objective, direction="down")
    if rise and (low or "improv" in text):
        return "rank_change", order, Condition(metric_id=objective, direction="up")
    if up or rise or "growth" in text:
        return "rank_change", order, None
    if _CHANGE.search(text):
        if (high or low) and not sweep and not re.search(r"\b(?:best|worst)\b", text):
            return "A change can be up or down. Ask for the largest increase or the largest decrease."
        return "rank_change", order, None
    return "rank_level", order, None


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
    if _OWN_PAST.search(text):
        return clarify(
            "Comparing a company with its own past is a change. Ask which one improved or declined the most."
        )
    period, clear = _window(text)
    if request.window:
        # A selection can settle an unsupported period, but cannot replace one that was understood.
        if period and period != request.window.kind:
            return clarify("The period in the question differs from the selected window. Change one of them.")
        window = request.window
    elif not clear:
        return clarify("Choose a supported reporting window.", ["two_ttm", "ttm", "latest_quarter", "fiscal_year"])
    else:
        quarters: Literal[4, 8] = 4 if period in {"ttm", "latest_quarter"} else 8
        window = Window.model_validate({"kind": period or "two_ttm", "quarters": quarters})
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
    order: Literal["min", "max"] = "max"
    objective = None
    if _RANK.search(objective_text) or join or theme == "operating_efficiency":
        named_first = {k for pos, k in phrases if pos < len(objective_text)}
        if theme and theme != "operating_efficiency":
            return clarify("This theme has no single ranking. Choose one measure to rank.", metrics)
        if join and not named_first and not theme:
            return clarify("Which measure should be ranked?", metrics)
        if not theme and len(named_first or metrics) > 1:
            return clarify("Choose one ranking objective or compare levels without ranking.", metrics)
        ranked = _order(objective_text, metrics[0])
        if isinstance(ranked, str):
            return clarify(ranked)
        goal, order, implied = ranked
        if not theme:
            objective = metrics[0]
            if implied:
                conditions.insert(0, implied)
    elif _EXPLAIN.search(text) or "break down" in text:
        goal = "explain_difference"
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
