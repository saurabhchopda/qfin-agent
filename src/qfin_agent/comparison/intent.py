"""Closed grammar. A metric phrase does not authorize dropping its qualifiers."""

import json
import re
from collections.abc import Sequence
from datetime import UTC, date, datetime, time
from itertools import pairwise
from typing import Literal

from qfin_agent.comparison.contracts import ComparisonIntent, ComparisonRequest, Condition, Unsupported, Window
from qfin_agent.comparison.entities import identifiers, resolve
from qfin_agent.data.sessions import NEW_YORK
from qfin_agent.financials.contracts import Entity
from qfin_agent.financials.registry import METRICS, ROOT, Glossary

_DATE = re.compile(r"\b(?:as of|looking back to)\s+(\d{4}-\d\d-\d\d)\b", re.I)
_JOIN = re.compile(r"\b(?:while|despite|and also|among (?:those|companies) (?:that|who))\b")
_RISING = r"rais\w*|increas\w*|ris(?:e|es|en|ing)|rose|grew|grow(?:s|n|ing|th)?|gain\w*|improv\w*|expan\w*|widen\w*|up"
_FALLING = (
    r"fell|fall(?:s|en|ing)?|declin\w*|decreas\w*|cut(?:s|ting)?|reduc\w*|down|drop\w*|"
    r"weakens(?= (?:the )?(?:most|least|fastest)\b)"
)
_UP = re.compile(rf"\b(?:{_RISING}|higher)\b")
_DOWN = re.compile(rf"\b(?:{_FALLING}|lower)\b")
_MOVE = re.compile(rf"\b(?:{_RISING}|{_FALLING}|chang(?:e|es|ed))\b")
_NOUN = (
    r"(?:growth(?: rates?)?|(?:increase|decrease|decline|rise|fall|gain|drop|cut|reduction|improvement|change)s?|"
    r"expansion)"
)
_EXPLAIN = re.compile(r"\b(?:explain\w*|why|drove|drivers?|reasons?|commentary|management|attribut\w*|bridge)\b")
_CHANGE = re.compile(r"\bchang(?:e|es|ed)\b")
# Growth is a signed rate, so a company with the least growth can have declined. These words require a rise.
_RISE = re.compile(r"\b(?:rais\w*|increas\w*|ris(?:e|es|en|ing)|rose|gain\w*|expan\w*|widen\w*|improv\w*|up)\b")
_HIGH = (
    r"(?:highest|largest|larger|most|biggest|bigger|greatest|greater|strongest|stronger|best|better|higher|"
    r"fastest|faster)"
)
_LOW = r"(?:lowest|least|lower|smallest|smaller|weakest|weaker|worst|slowest|slower)"
_SIZE = re.compile(rf"\b(?:{_HIGH}|{_LOW})\b")
_RANK = re.compile(
    rf"\b(?:{_HIGH}|{_LOW}|rank|ranks|ranked|leader|leads?|(?<!what )led(?! to)|(?:is|comes) last (?:on|in|by|for))\b"
)
_ADVERB = r"(?:most|least|fastest|faster|slowest|slower)"
_SPLIT = re.compile(r"\b(?:and|but|or|who|whose|which|what|how|why|if)\b|[,:]")
# "µ" stands for a measure. A change is ranked only when it is said of the measure itself.
_AT = r"(?: (?:at|of|for|in)\b(?: (?:and|or|both)\b|,| )*)?"
_NOUN_OF = re.compile(
    rf"µ(?: year over year| yoy)? {_NOUN}\b|\b{_NOUN}{_AT} (?:in|of) (?:(?:the|its|their) )*µ"
    rf"|µ{_AT} (?:has|had) (?:the |a )?(?:{_HIGH}|{_LOW}) {_NOUN}\b"
)
_VERB_OF = re.compile(
    rf"\b(?:{_RISING}|{_FALLING}|changed)(?: (?:the )?{_ADVERB})?(?: (?:the|its|their))* µ"
    rf"|µ{_AT}(?:,? or\b,?)?(?: (?:is|are|has|have|had|was|were|did|been|also))*"
    rf" (?:{_RISING}|{_FALLING}|chang(?:e|es|ed))\b"
)
# "Which grew fastest?" and "who had the strongest growth?" rely on a measure named before.
_ELLIPSIS = re.compile(
    rf"\b(?:{_RISING}|{_FALLING}|changed)(?: (?:the|it|its))* {_ADVERB}\b|\b{_ADVERB} (?:{_RISING}|{_FALLING})\b"
    rf"|\b(?:{_HIGH}|{_LOW}) {_NOUN}\b|\b(?:by|on) {_NOUN}\b"
)
_SIZED_NOUN = re.compile(
    rf"\b(?:{_HIGH}|{_LOW}) {_NOUN}\b|"
    rf"\b(?:whose|is|was) {_NOUN} (?:(?:is|was|at|or|and|,) ?)*(?:the )?(?:{_HIGH}|{_LOW})\b"
)
# The change only selects companies or dates here, or explains something.
_ASIDE = re.compile(
    rf"\b(?:with|during|after|since|given|following|period of) (?:(?:the|a|consolidated|{_HIGH}|{_LOW}) )*"
    rf"(?:µ|{_RISING}|{_FALLING})\b"
)
_EXPLANATION = re.compile(
    r"\bmost of (?:the|its|their)\b|\bbest explanation\b|\bmost explains?\b|"
    r"^\W*what (?:drove|explains?|explained)\b(?!.*\b(?:who|which|whose)\b)"
)
_COMPANY_SIZE = re.compile(
    r"\b(?:larg|bigg|small)(?:er|est) compan(?:y|ies)\b|\bcompany (?:is|was) (?:the )?(?:larg|bigg|small)(?:er|est)\b"
)
# "Compare revenue growth. Which improved the most?" asks how growth changed.
_THEN_CHANGED = re.compile(
    r"\b(?:which|who|whose)(?: \w+)? (?:improved|increased|rose|gained|changed|declined|fell|dropped)\b(?!.*µ)"
)
_OTHER_SUBJECT = re.compile(rf"\b(?:{_HIGH}|{_LOW}) (?:drivers?|reasons?|counter ?evidence|evidence|challenges?)\b")
_EARLIER = re.compile(
    r"\b(?:year over year|yoy|(?:versus|vs|against|compared (?:with|to)|than(?: in| over)?) (?:(?:the|its|their) )?"
    r"(?:a year ago|previous|prior|preceding|last)|than (?:it|they) (?:was|were))\b"
)
_SWEEP = re.compile(
    rf"\b(?:from )?(?:({_HIGH}|high) to (?:{_LOW}|low)|({_LOW}|low) to (?:{_HIGH}|high)|({_HIGH}|{_LOW}) first)\b"
)
# These contain a size or direction word that says nothing about the ranking.
_IDIOM = re.compile(
    r"\b(?:look up|up to|at (?:least|most)|break(?:ing)? down|line(?: them)? up|"
    r"chang(?:e|es|ed) (?:the|that|this|your) (?:conclusion|result|answer|ranking|judge?ment|assessment))\b"
)
_PLACES = [
    (re.compile(rf"\b(?:at|by) (?:the|a) {_HIGH} rate\b"), "the fastest"),
    (re.compile(rf"\b(?:at|by) (?:the|a) {_LOW} rate\b"), "the slowest"),
    (re.compile(r"\bfirst to last\b"), "highest to lowest"),
    (re.compile(r"\blast to first\b"), "lowest to highest"),
    (re.compile(r"\brank(?:s|ed)? first\b"), "highest"),
    (re.compile(r"\b(?:rank(?:s|ed)?|is|comes) last\b(?= (?:on|in|by|for)\b|\W*$)"), "lowest"),
]
_COUNTED = r"(?:(?:last|past|latest|previous|prior|preceding|trailing) )?"
_PERIODS = {
    "latest_quarter": re.compile(r"\b(?:latest|last) (?:fiscal )?quarter\b"),
    "fiscal_year": re.compile(
        r"\b(?:(?:latest|last) )?(?<!prior )(?<!previous )(?<!preceding )fiscal year\b"
        r"(?: (?:versus|vs|against|compared (?:with|to)) (?:the )?(?:previous|prior|preceding) (?:fiscal )?year\b)?"
    ),
    "ttm": re.compile(
        rf"\b(?:{_COUNTED}(?:4|four) (?:comparable |aligned )?quarters|ttm|"
        r"(?:trailing|last|past|latest) (?:twelve|12) months)\b"
    ),
    "two_ttm": re.compile(rf"\b{_COUNTED}(?:8|eight) (?:comparable |aligned )?quarters\b"),
}
_OTHER_PERIOD = re.compile(
    r"\b(?:first|second|last) (?:(?:4|8|four|eight|fiscal|comparable) )*"
    r"(?:quarters?|months?|years?|periods?|4|8|four|eight)\b"
)
# Removed company names leave several spaces, so this only matches a company compared with itself.
_OWN_PAST = re.compile(
    r"\bthan(?: (?:in|the|a|its|their|it|they|was|were|had|last|latest|prior|previous|past|this|fiscal))*"
    r" (?:years?|quarters?|months?)\b"
)
_FALLBACK = ["capital_expenditure", "capex_intensity", "operating_margin", "free_cash_flow_margin"]
_NEUTRAL = frozenset(
    """\
a about across against aligned also among an and answer any are as at basis best better between bigger
biggest both break by can challenge challenged challenges change changed changes comment commentary companies company
comparable comparative compare compared comparing comparison conclusion consolidated contradict contradicts
corporate counter counterevidence currently cut cuts cutting decline declined declines declining decrease
decreased decreases decreasing despite details did differ difference differences different do does down drive driver
drivers drives drop dropped drops drove during each eight end ending evidence expanded expansion explain
explainable explains explanation fall fallen falling falls faster fastest fell figures first fiscal for
four from gain gained gains give greater greatest grew grow growing growth had has have high higher highest historical
history how i if improve improved improvement improvements improving in increase increased increases
increasing is it its judgement judgment larger largest last latest lead leader leads least led less level levels look
low lower lowest management me months more most of on only or over past performance period periods please
preceding previous prior quarter quarterly quarters raise raised raises raising rank rate ranked ranking ranks readings
reason reasons recent reduced reducing reduction replay report result results rise risen rises rising rose s same second
separately show side slower slowest smaller smallest sources stronger strongest structure structures supports table
tell than that the their them these they this time to total trailing trend trends ttm twelve undermine
undermines up us using versus vs was weakens weaker weakest were what which while who whose why widened window made
much grown fast many times line assessment speaks shows with worst would year you your yoy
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


def _window(text: str) -> tuple[list[str], list[str]]:
    """Return the stated periods, and the windows that could settle one that is not supported as written."""
    found = []
    for kind, pattern in _PERIODS.items():
        text, count = pattern.subn(" § ", text)
        found.extend([kind] * bool(count))
    if "latest_quarter" in found:
        text = re.sub(r"\b(?:versus|vs|compared (?:with|to)) a year ago\b", " ", text)
    text = re.sub(r"\b(?:year over year|yoy)\b", " ", text)
    text = re.sub(
        r"\b(?:versus|vs|against|compared (?:with|to)) (?:the )?(?:previous|prior|preceding) period\b", " ", text
    )
    text = " ".join(text.split())
    quarter = re.search(r"\b(?:quarters?|months?)\b", text)
    if _RANK.search(text) and "latest_quarter" not in found:
        quarter = quarter or re.search(r"\bquarterly\b", text)
    year = re.search(r"\byears?\b", text)
    period = re.search(r"\b(?:previous|prior|preceding|first|second|last|this) periods?\b", text)
    # "The first four of the last eight quarters" is not the last eight quarters.
    qualified = re.search(r"\b(?:first|second|this|second to) (?:§|4|8|four|eight)", text)
    if not (quarter or year or period or qualified):
        return found, []
    if found:
        return found, found
    windows = ["two_ttm", "ttm"] + ["latest_quarter"] * (not year) + ["fiscal_year"] * (not quarter)
    return found, windows


type _Reading = tuple[Literal["rank_change", "rank_level"], Literal["min", "max"], Condition | None]


def _changes(text: str, *, ranked: bool, sized: bool, adjective: bool) -> bool | str:
    """Decide whether the text ranks a change. Return a question if a level and a change are both possible."""
    separate = "The question asks about a level and a change. Ask for one of them."
    moves = list(_MOVE.finditer(text))
    if not moves:
        return False
    for one, two in pairwise(moves):
        if not _SPLIT.search(text[one.end() : two.start()]):
            return "Ask for the change in a measure, not for a change in its growth."
    nouns, verbs = (list(pattern.finditer(text)) for pattern in (_NOUN_OF, _VERB_OF))
    # "The highest revenue" is a level, whatever is said about it next.
    verbs = [m for m in verbs if not re.search(rf"\b(?:{_HIGH}|{_LOW}) $", text[: m.start()]) or m[0][0] != "µ"]
    if re.search(rf"\b(?:did|does) (?!.*\bhave\b).*\b(?:{_HIGH}|{_LOW}) µ (?!growth){_NOUN}\b", text):
        return separate
    attached = {i for m in [*nouns, *verbs] for i in range(*m.span()) if text[i] == "µ"}
    alone = text.count("µ") - len(attached)
    if attached:
        if alone or re.search(rf"\bto (?:(?:the|its|their) )?(?:{_HIGH}|{_LOW})\b", text):
            return separate
        # "Both grew revenue. Which is larger?" could mean either one.
        led = re.search(rf"\b(?:leads?|led|rank\w*) (?:in|on|by) (?:{_RISING}|{_FALLING})\b", text)
        if not nouns and not _SIZED_NOUN.search(text) and (adjective or (ranked and not sized and not led)):
            return separate
        return True
    found = _ELLIPSIS.search(text) or _SIZED_NOUN.search(text)
    if not found:
        return separate
    others = text[: found.start()] + " " + text[found.end() :]
    if "µ" in text and (_RANK.search(others) or (ranked and not sized)):
        return separate
    return True


def _order(text: str, objective: str, earlier: str = "") -> _Reading | str:
    """Read direction, size and change separately. Return a question when they do not determine a ranking."""
    past = _EARLIER.search(text)  # Before spaces collapse. A removed name after "than" compares companies.
    text = " ".join(re.sub(r"\s's\b", " ", text).split())
    for pattern, place in _PLACES:
        text = pattern.sub(place, text)
    if re.search(
        r"\b(?:each(?! company (?:by|on)\b)|most of|how many)\b[^,]*\b(?:quarters?|years?|months?|periods?)\b"
        r"|\bwhich of(?: (?:the|these|those|last|latest|past|previous|prior|preceding|trailing|fiscal|comparable|"
        r"4|8|12|four|eight|twelve))* (?:quarters?|years?|months?|periods?)\b"
        r"|\bhow many times (?:did|has|was)\b",
        text,
    ):
        return "Rankings compare one period for each company. Ask for the highest or the lowest in that period."
    about = text + " " + earlier
    moving = bool(_MOVE.search(about))
    if moving and (_COMPANY_SIZE.search(text) or (_ASIDE.search(text) and _SIZE.search(text))):
        return "The question asks about a level and a change. Ask for one of them."
    if re.search(r"\bgrowth\b", about) and _THEN_CHANGED.search(text):
        return "Ask for the change in a measure, not for a change in its growth."
    subject = _OTHER_SUBJECT.search(text)
    text = _OTHER_SUBJECT.sub(" ", text)
    if _EXPLANATION.search(text) or (subject and not _SIZE.search(text)) or re.search(r"\bwhich cost\b", text):
        return "Rankings compare companies. Ask which company is highest or lowest, or ask for an explanation."
    ranked = bool(_RANK.search(text))
    sweep = _SWEEP.search(text)
    start = next((word for word in sweep.groups() if word), "") if sweep else ""
    text = _SWEEP.sub(" ", text)
    for pattern in [*_PERIODS.values(), _OTHER_PERIOD]:
        text = pattern.sub(" ", text)
    text = " ".join(text.split())
    if re.search(r"\b(?:first|second|last)\b", text):
        return "Ask for the highest or the lowest. The table shows every other place."
    sizes = [m[0] for m in _SIZE.finditer(text)]
    words = [{"high": "highest", "low": "lowest"}.get(start, start)] * bool(start) + sizes
    high, low = (any(re.fullmatch(side, w) for w in words) for side in (_HIGH, _LOW))
    if high and low:
        return "Choose either the highest or the lowest."
    if words and re.search(
        rf"\b(?:{_HIGH}|{_LOW}) differences?\b|\bdifferences? (?:in|between)\b.*\b(?:{_HIGH}|{_LOW})\b", text
    ):
        return "Ask which company is highest or lowest. The answer shows the difference."
    order: Literal["min", "max"] = "min" if low else "max"
    adjective = any(not re.fullmatch(_ADVERB, w) for w in sizes)
    changes = _changes(text, ranked=ranked, sized=bool(sizes), adjective=adjective)
    if isinstance(changes, str):
        return changes
    moves = list(_MOVE.finditer(text))
    if not changes and _MOVE.search(earlier):
        # "Compare revenue growth. Who leads?" takes the change from the sentence before.
        earlier = " ".join(earlier.split())
        moves = list(_MOVE.finditer(earlier))
        plain = {m[0] for m in moves} == {"growth"} and not _EXPLAIN.search(earlier)
        if not plain or _changes(earlier, ranked=False, sized=False, adjective=False) is not True:
            return "The question asks about a level and a change. Ask for one of them."
    said = " ".join(m[0] for m in moves)
    up, down = bool(_UP.search(said)), bool(_DOWN.search(said))
    if up and down:
        return "Specify whether to rank increases or decreases."
    if down:
        # The largest decline is the smallest signed change. A rise cannot win a decline screen.
        small = low and "worst" not in words
        return "rank_change", "max" if small else "min", Condition(metric_id=objective, direction="down")
    if _RISE.search(said) and (low or "improv" in said):
        return "rank_change", order, Condition(metric_id=objective, direction="up")
    if up:
        return "rank_change", order, None
    if moves:
        if sizes and not {"best", "worst"} & set(words):
            return "A change can be up or down. Ask for the largest increase or the largest decrease."
        return "rank_change", order, None
    if sizes and re.search(r"\btrends?\b", text):
        return "A trend can be up or down. Ask for the highest level, the largest increase or the largest decrease."
    comparative = re.search(r"\b(?:higher|lower|larger|smaller|bigger|greater|better|weaker|stronger)\b", text)
    # "The latest four quarters against the prior four" only describes the window.
    before = r"\b(?:previous|prior|preceding) (?:period|(?:4|8|four|eight) (?:comparable )?quarters)\b"
    window = past and re.search(r"\b(?:latest|last|past|trailing) (?:4|8|four|eight|twelve|12)\b", past.string)
    if past and (comparative or (not window and re.search(before, past.string))):
        return "Comparing with an earlier period is a change. Ask for the largest increase or the largest decrease."
    return "rank_level", order, None


def _ranking(text: str, objective: str) -> _Reading | str:
    """Read the ranking from the sentence that asks for it. Other sentences may not say something else."""
    sentences = [m.span() for m in re.finditer(r"[^.?!;]+", text)]
    asked = [s for s in sentences if _SIZE.search(text, *s)]
    asked = [s for s in asked if not _OTHER_SUBJECT.search(text, *s)] or asked
    asked = asked or [s for s in sentences if _RANK.search(text, *s)] or sentences
    readings: list[_Reading] = []
    for lo, hi in asked:
        reading = _order(text[lo:hi], objective, "" if "µ" in text[lo:hi] else text[:lo])
        if isinstance(reading, str):
            return reading
        readings.append(reading)
    if any(r != readings[0] for r in readings):
        return "Ask for one ranking at a time."
    goal, _, condition = first = readings[0]
    other = " ".join(text[lo:hi] for lo, hi in sentences if (lo, hi) not in asked)
    up, down = bool(_UP.search(other)), bool(_DOWN.search(other))
    declined = condition is not None and condition.direction == "down"
    if goal == "rank_level" and (up or down or _CHANGE.search(other)):
        return "The question ranks a level and also asks about a change. Ask for one of them."
    if goal == "rank_change" and ((down and not declined) or (up and declined)):
        return "Specify whether to rank increases or decreases."
    return first


def _phrases(text: str, glossary: Glossary) -> tuple[list[tuple[int, str]], str, str]:
    """Return the measures, the text without them, and the text with each replaced by a mark."""
    phrases = [(p, k) for k, items in glossary.metrics.items() for p in items]
    found = []
    rest = text
    for phrase, key in sorted(phrases, key=lambda item: -len(item[0])):
        while match := _phrase(rest, phrase):
            found.append((match.start(), key))
            rest = rest[: match.start()] + " " * len(phrase) + rest[match.end() :]
    while m := _phrase(rest, "margins"):
        found.extend([(m.start(), "gross_margin"), (m.start() + 1, "operating_margin")])
        rest = rest[: m.start()] + " " * len("margins") + rest[m.end() :]
    marked = [" " if a != b else a for a, b in zip(text, rest, strict=True)]
    for at, _ in found:
        marked[min(at, len(marked) - 1)] = "µ"
    return sorted(found), rest, "".join(marked)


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
    text = re.sub(r"\bmost recent\b", "latest", text.replace("vs.", "vs "))
    text = re.sub(r"^\s*first,", " ", text)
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
    periods, windows = _window(text)
    if len(periods) > 1:
        return clarify("The question names more than one reporting period. Choose one.")
    period = periods[0] if periods else None
    if request.window:
        # A selection can settle an unsupported period, but cannot replace one that was understood.
        kind = request.window.kind
        if (period and period != kind) or (windows and kind not in windows):
            return clarify("The period in the question differs from the selected window. Change one of them.")
        window = request.window
    elif windows:
        return clarify("Choose a supported reporting window.", windows)
    else:
        quarters: Literal[4, 8] = 4 if period in {"ttm", "latest_quarter"} else 8
        window = Window.model_validate({"kind": period or "two_ttm", "quarters": quarters})
    phrases, rest, marked = _phrases(text, glossary)
    if window.kind == "latest_quarter":
        rest = re.sub(r"\b(?:versus|vs|compared (?:with|to)) a year ago\b", " ", rest)
    rest = rest.replace("12 months", "months")
    if "generate from operations" in text:
        rest = rest.replace("how much cash", " ")
    metrics = list(dict.fromkeys(k for _, k in phrases))
    theme = next((k for k in glossary.themes if _phrase(text, k.replace("_", " "))), None)
    if theme:
        name = theme.replace("_", " ")
        rest = rest.replace(name, " ")
        marked = marked.replace(name, "µ" + " " * (len(name) - 1))
        metrics = list(dict.fromkeys([*glossary.themes[theme], *metrics]))
    if request.metrics:
        if set(request.metrics) - METRICS.keys():
            return refuse("metric", "Unknown metric. Choose a registered formula.", list(METRICS))
        if set(metrics) - set(request.metrics):
            return clarify("The requested metrics conflict with the selection.", list(METRICS))
        metrics = list(dict.fromkeys([*metrics, *request.metrics]))
    if not metrics:
        return clarify("Which measures should be compared?", list(METRICS))
    rest = re.sub(r"\bcost (?:structures?|lines?)\b", " ", rest)
    # A suffix is as material as a prefix. Reject remaining unreviewed content on either side.
    for word in re.findall(r"[\w]+", rest):
        if word not in _NEUTRAL and word not in {"4", "8"}:
            return refuse(word, f"Cannot account for “{word}” in the consolidated measures.", _FALLBACK)
    explained = bool(_EXPLAIN.search(text) or re.search(r"\bbreak(?:ing)? down\b", text))
    text, marked = (_IDIOM.sub(lambda m: " " * len(m[0]), t) for t in (text, marked))
    join = _JOIN.search(text)
    objective_text = text[: join.start()] if join else text
    conditions = []
    if join:
        constraint = text[join.end() :]
        if re.match(r"\s{2,}(?:'s\b|(?!or\b|and\b)\w)", constraint):
            return clarify("A condition applies to every company. Remove the company from the condition.", metrics)
        if re.match(r"\s*(?:did|does|do|is|are|was|has|have|how|what|why|who|which)\b", constraint):
            return clarify("Ask one question at a time.", metrics)
        targets = {k for pos, k in phrases if pos >= join.end()}
        up, down = bool(_UP.search(constraint) or "spending more" in constraint), bool(_DOWN.search(constraint))
        if len(targets) != 1 or up == down:
            return clarify("Specify one measure and one direction for the condition.", metrics)
        if _SIZE.search(re.sub(r"\b(?:higher|lower)\b", " ", constraint)):
            return clarify("A condition can only say whether a measure rose or fell.", metrics)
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
        ranked = _ranking(marked[: len(objective_text)], metrics[0])
        if isinstance(ranked, str):
            return clarify(ranked)
        goal, order, implied = ranked
        if theme and (goal != "rank_level" or conditions or set(metrics) - set(glossary.themes[theme])):
            return clarify("Operating efficiency compares current levels. Choose one measure to rank.", metrics)
        if not theme:
            objective = metrics[0]
            if implied:
                conditions.insert(0, implied)
    elif explained:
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
        wants_explanation=explained or bool(join),
    )
