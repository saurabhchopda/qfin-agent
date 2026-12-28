import random
import string

import pytest

from qfin_agent.comparison.contracts import ComparisonRequest, Window
from qfin_agent.comparison.intent import _DOWN, _NEUTRAL, _UP, interpret, resolve_as_of
from qfin_agent.financials.contracts import Entity
from qfin_agent.financials.registry import load_glossary

NAMES = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet",
    "COST": "Costco",
    "WMT": "Walmart",
    "META": "Meta",
    "BANK": "Fictional bank",
}
COMPANIES = [
    Entity(
        cik=i + 1000,
        issuer_id=k,
        tickers=[k],
        name=v,
        aliases=[],
        sic=None,
        fiscal_year_end="",
        template="financial" if k == "BANK" else "general",
    )
    for i, (k, v) in enumerate(NAMES.items())
]
GLOSSARY = load_glossary()
FLAGSHIP = (
    "Compare Microsoft, Alphabet and Meta over the last eight comparable quarters. "
    "Which company improved operating margin the most while increasing capital expenditure?"
)


def parse(text, **kwargs):
    req = ComparisonRequest(question=text, as_of=resolve_as_of("2026-12-27", text), **kwargs)
    return interpret(req, COMPANIES, GLOSSARY)


def test_scenarios():
    first = parse(FLAGSHIP)
    assert first.status == "ok"
    assert first.goal == "rank_change"
    assert first.objective == "operating_margin"
    assert [(c.metric_id, c.direction) for c in first.conditions] == [
        ("operating_margin", "up"),
        ("capital_expenditure", "up"),
    ]
    assert all(word in first.reading for word in ["MSFT", "GOOGL", "META", "four", "Capital expenditure up"])
    second = parse("Apple versus Microsoft. Which has stronger operating efficiency? Show counter-evidence.")
    assert second.theme == "operating_efficiency"
    assert len(second.metrics) == 4
    retail = parse("Explain differences between Walmart and Costco in margins, inventory turnover and working capital")
    assert retail.metrics == ["gross_margin", "operating_margin", "inventory_turnover", "operating_working_capital"]
    assert retail.wants_explanation
    instant = resolve_as_of(None, "As of 2024-01-01")
    assert instant.isoformat() == "2024-01-02T04:59:59.999999+00:00"
    earlier = ComparisonRequest(question="As of 2024-01-01 " + FLAGSHIP, as_of=instant)
    assert interpret(earlier, COMPANIES, GLOSSARY).goal == "rank_change"
    last = parse("Which of Apple and Microsoft had better return on AI infrastructure investments?")
    assert last.status == "unsupported"
    assert len(last.options) == 4
    assert not last.metrics


@pytest.mark.parametrize(("phrase", "metric"), [(p, k) for k, v in GLOSSARY.metrics.items() for p in v])
@pytest.mark.parametrize(
    ("when", "kind"),
    [("latest quarter", "latest_quarter"), ("last four quarters", "ttm"), ("fiscal year", "fiscal_year")],
)
def test_phrasings(phrase, metric, when, kind):
    intent = parse(f"Compare Apple and Microsoft on {phrase} over the {when}")
    assert intent.status == "ok"
    assert intent.metrics == [metric]
    assert intent.window.kind == kind


@pytest.mark.parametrize(
    "phrase",
    [
        "cloud operating margin",
        "AI capex",
        "per employee sales",
        "EPS",
        "forecast next year",
        "should I buy",
        "adjusted gross margin",
        "operating margin of devices",
        "net margin per user",
        "free cash flow per share",
        "net margin in Canada",
        "recurring revenue",
    ],
)
def test_unsupported(phrase):
    result = parse("AAPL vs WMT " + phrase)
    assert result.status == "unsupported"
    assert not result.metrics


def test_disambiguation_and_explicit_fields():
    assert parse("Compare Apple and Microsoft EBITDA").status != "ok"
    assert parse("Compare Apple and Microsoft on net margin over the last six quarters").status == "clarify"
    assert parse("Compare Apple and Microsoft on net margin as of 2023-01-01").status == "clarify"
    assert parse("Compare Apple and Microsoft", issuers=["MSFT", "META"]).status == "clarify"
    assert parse("Compare operating margin", issuers=["1000", "MSFT"]).issuers == ["AAPL", "MSFT"]
    assert parse("Compare AAPL and UNKNOWN on sales").status == "clarify"
    assert parse("Compare AAPL and BANK on sales").status == "unsupported"
    assert parse("Compare Apple and Microsoft", metrics=["revenue"]).metrics == ["revenue"]
    assert parse("Compare AAPL MSFT GOOGL COST WMT META on sales").status == "clarify"
    assert parse("Compare retail on revenue").issuers == ["COST", "WMT"]


def test_fuzz():
    rng = random.Random(5)  # noqa: S311
    for _ in range(250):
        parse("".join(rng.choices(string.printable, k=rng.randint(3, 500))))


def test_historical_instant_and_sell_through():
    request = ComparisonRequest.model_validate(
        {"question": "As of 2024-01-01, compare Apple and Microsoft on sales", "as_of": "2024-01-01T00:00:00Z"}
    )
    assert interpret(request, COMPANIES, GLOSSARY).status == "ok"
    assert parse("How many times did Walmart and Costco sell through their average stock?").metrics == [
        "inventory_turnover"
    ]
    assert parse("Should I sell Apple or Microsoft?").status == "unsupported"


def test_year_ago_is_a_quarterly_comparison_only():
    question = "Compare operating margin for Apple and Microsoft in the latest quarter versus a year ago."
    intent = parse(question)
    assert intent.status == "ok"
    assert intent.window.kind == "latest_quarter"
    assert parse(question.replace("a year ago", "five years ago")).status != "ok"
    assert parse(question.replace("in the latest quarter ", "")).status != "ok"


@pytest.mark.parametrize(("word", "order"), [("higher", "max"), ("lower", "min")])
def test_growth_is_a_change_even_with_level_comparatives(word, order):
    intent = parse(f"Which of Apple or Microsoft has {word} revenue growth?")
    assert intent.goal == "rank_change"
    assert intent.order == order
    assert not intent.conditions


def test_incompatible_rankings_need_clarification():
    intent = parse("Who has the highest operating margin and the lowest capital expenditure, Meta or Microsoft?")
    assert intent.status == "clarify"


def test_named_objective_is_independent_of_structured_selection_order():
    intent = parse(FLAGSHIP, metrics=["capital_expenditure", "operating_margin"])
    assert intent.objective == "operating_margin"
    assert [c.metric_id for c in intent.conditions] == ["operating_margin", "capital_expenditure"]


def test_ambiguous_previous_quarter_cannot_default_to_eight_quarters():
    assert parse("Compare operating margin for Microsoft and Meta for the previous quarter").status == "clarify"


@pytest.mark.parametrize(
    ("scope", "kind"),
    [("last four quarters", "two_ttm"), ("last eight quarters", "ttm"), ("latest fiscal year", "latest_quarter")],
)
def test_selected_window_cannot_override_the_period_in_the_question(scope, kind):
    question = f"Compare operating margin for Microsoft and Meta over the {scope}"
    intent = parse(question, window=Window(kind=kind))
    assert intent.status == "clarify"
    assert not intent.options  # Offering the windows again would repeat the conflict.
    assert parse(question, window=parse(question).window).status == "ok"


def test_choosing_an_offered_window_resolves_an_unsupported_period():
    question = "Compare operating margin for Microsoft and Meta for the previous quarter"
    assert "ttm" in parse(question).options
    chosen = Window(kind="ttm", quarters=4)
    intent = parse(question, window=chosen)
    assert intent.status == "ok"
    assert intent.window == chosen


@pytest.mark.parametrize(
    ("words", "goal", "order", "direction"),
    [
        # Levels. A stated sweep takes its direction from the first word.
        ("has the highest", "rank_level", "max", None),
        ("has the lowest", "rank_level", "min", None),
        ("has the weaker", "rank_level", "min", None),
        # The smallest decline is the highest signed change, whichever word says small.
        ("had the largest decline in", "rank_change", "min", "down"),
        ("had the worst decline in", "rank_change", "min", "down"),
        ("had the smallest decrease in", "rank_change", "max", "down"),
        ("had the lowest decrease in", "rank_change", "max", "down"),
        ("had the lower drop in", "rank_change", "max", "down"),
        ("had the slowest decline in", "rank_change", "max", "down"),
        # A small increase is still an increase. Growth is a signed rate.
        ("had the smallest increase in", "rank_change", "min", "up"),
        ("had the least improvement in", "rank_change", "min", "up"),
        ("had the largest increase in", "rank_change", "max", None),
        ("had the slowest growth in", "rank_change", "min", None),
        ("had the faster growth in", "rank_change", "max", None),
    ],
)
def test_direction_size_and_change_are_read_separately(words, goal, order, direction):
    intent = parse(f"Which company {words} operating margin, Microsoft or Meta?")
    assert intent.status == "ok"
    assert (intent.goal, intent.order) == (goal, order)
    assert [c.direction for c in intent.conditions] == ([direction] if direction else [])


@pytest.mark.parametrize(
    ("sweep", "order"),
    [("from highest to lowest", "max"), ("lowest to highest", "min"), ("from best to worst", "max")],
)
def test_sorted_lists_use_the_stated_direction(sweep, order):
    assert parse(f"Rank Microsoft and Meta by operating margin {sweep}").order == order


@pytest.mark.parametrize(
    "question",
    [
        "Whose operating margin changed the least, Microsoft or Meta?",
        "Who had the largest change in operating margin, Microsoft or Meta?",
        "Which has the highest and which has the lowest operating margin, Microsoft or Meta?",
        "Which has the stronger financial performance, Microsoft or Meta?",
        "Which of Microsoft or Meta has a higher operating margin than last year?",
        "Which of Microsoft or Meta has a higher operating margin than last quarter?",
        "Who had the highest operating margin last year, Microsoft or Meta?",
        "Who had the highest operating margin in the first quarter, Microsoft or Meta?",
        "Compare operating margin for Microsoft and Meta this quarter",
        "Compare operating margin for Microsoft and Meta for the previous fiscal year",
        "Compare operating margin for Microsoft and Meta over the latest quarter and the last eight quarters",
        "Who improved operating margin the most over the last four months, Microsoft or Meta?",
    ],
)
def test_ambiguous_size_or_period_needs_clarification(question):
    assert parse(question).status == "clarify"


@pytest.mark.parametrize(
    ("period", "kind"),
    [
        ("over the last twelve months", "ttm"),
        ("in the most recent quarter", "latest_quarter"),
        ("for the last fiscal year", "fiscal_year"),
        ("over the last eight comparable quarters", "two_ttm"),
        ("over the latest four quarters against the prior four", "ttm"),
    ],
)
def test_supported_periods_are_still_understood(period, kind):
    intent = parse(f"Which has the highest operating margin {period}, Microsoft or Meta?")
    assert (intent.status, intent.window.kind, intent.order) == ("ok", kind, "max")


def test_comparison_with_a_peer_in_the_latest_quarter_is_not_a_change():
    intent = parse("Is the operating margin higher at Microsoft than Meta last quarter?")
    assert (intent.goal, intent.window.kind) == ("rank_level", "latest_quarter")


def test_several_selected_measures_do_not_choose_an_objective():
    question = "Who has the highest, Microsoft or Meta?"
    assert parse(question, metrics=["revenue", "operating_margin"]).status == "clarify"
    assert parse(question, metrics=["operating_margin"]).objective == "operating_margin"


@pytest.mark.parametrize(
    ("words", "order", "direction"),
    [
        ("Whose operating margin has grown the most", "max", None),
        ("Whose operating margin has risen the most", "max", None),
        ("Whose operating margin has risen the least", "min", "up"),
        ("Whose operating margin rises the most", "max", None),
        ("Whose operating margin is up the least", "min", "up"),
        ("Who had the largest fall in operating margin", "min", "down"),
        ("Who had the smallest fall in operating margin", "max", "down"),
        ("Whose operating margin falls the most", "min", "down"),
        ("Whose operating margin has fallen the most", "min", "down"),
        ("Who is cutting operating margin the most", "min", "down"),
        ("Who had the largest reduction in operating margin", "min", "down"),
        ("Whose operating margin decreases the least", "max", "down"),
        ("Which had the highest operating margin growth rate", "max", None),
    ],
)
def test_every_form_of_a_direction_word_is_a_change(words, order, direction):
    intent = parse(words + ", Microsoft or Meta?")
    assert (intent.status, intent.goal, intent.order) == ("ok", "rank_change", order)
    assert [c.direction for c in intent.conditions] == ([direction] if direction else [])


def test_no_accepted_direction_word_is_ignored():
    stems = {
        _UP: ("rais", "increas", "ris", "rose", "gain", "grow", "grew", "expan", "widen", "improv", "higher"),
        _DOWN: ("fall", "fell", "declin", "decreas", "cut", "reduc", "drop", "lower", "down"),
    }
    for pattern, words in stems.items():
        accepted = {w for w in _NEUTRAL if w.startswith(words)}
        assert accepted
        assert not {w for w in accepted if not pattern.search(w)}


@pytest.mark.parametrize(
    ("words", "order"),
    [
        ("Which has the larger", "max"),
        ("Which has the bigger", "max"),
        ("Which has greater", "max"),
        ("Which has the smaller", "min"),
        ("Which has the weakest", "min"),
        ("Which led on", "max"),
        ("Which ranks first on", "max"),
        ("Who is ranked last on", "min"),
        ("Which is last on", "min"),
        ("Look up the lowest", "min"),
    ],
)
def test_size_and_position_words(words, order):
    intent = parse(words + " operating margin, Microsoft or Meta?")
    assert (intent.status, intent.goal, intent.order) == ("ok", "rank_level", order)


@pytest.mark.parametrize(
    ("sweep", "order"),
    [("from high to low", "max"), ("from low to high", "min"), ("from last to first", "min"), ("lowest first", "min")],
)
def test_position_sweeps(sweep, order):
    assert parse(f"Rank Microsoft and Meta by operating margin {sweep}").order == order


@pytest.mark.parametrize(
    "question",
    [
        "Who has the second highest operating margin, Microsoft, Meta or Alphabet?",
        "Who is second best on operating margin, Microsoft, Meta or Alphabet?",
        "Who had the highest operating margin in the previous period, Microsoft or Meta?",
        "Who had the highest operating margin in the first period, Microsoft or Meta?",
        "Who had the highest quarterly revenue, Apple or Alphabet?",
        "Who had the highest operating margin in the first four quarters, Microsoft or Meta?",
        "Who had the highest operating margin in the first four of the last eight quarters, Microsoft or Meta?",
        "Who had the highest operating margin in the first fiscal year, Microsoft or Meta?",
        "Who had the highest operating margin this fiscal year, Microsoft or Meta?",
        "Who has the highest revenue, Microsoft or Meta? Is it growing?",
        "Who has the lowest operating margin, Microsoft or Meta? Has it declined?",
        "Who has the highest operating margin, Microsoft or Meta? Explain what drove the increase.",
        "Which has the strongest operating margin trend, Apple or Microsoft?",
        "Who had the largest difference in operating margin, Apple or Microsoft?",
        "Revenue for Microsoft and Meta. Who is highest? Who is growing fastest?",
        "Which improved operating efficiency the most, Microsoft or Meta?",
        "How has operating efficiency changed at Microsoft and Meta?",
        "Which has the best operating efficiency while increasing capex, Microsoft or Meta?",
        "Which has stronger operating efficiency and capex, Microsoft or Meta?",
        "Who had the highest operating margin while capex increased the least, Microsoft or Meta?",
    ],
)
def test_words_that_cannot_be_honoured_need_clarification(question):
    assert parse(question).status == "clarify"


@pytest.mark.parametrize(
    ("question", "goal", "order"),
    [
        ("Compare revenue for Microsoft and Meta. Which grew fastest?", "rank_change", "max"),
        ("Compare Microsoft and Meta on revenue growth. Who leads?", "rank_change", "max"),
        ("Compare Microsoft and Meta on capex. Tell me which has the lowest.", "rank_level", "min"),
        ("Who improved net margin the most, Microsoft or Meta? Explain what drove the increase.", "rank_change", "max"),
        ("Who has the highest net margin, Microsoft or Meta? What would change that conclusion?", "rank_level", "max"),
        ("Who has the highest net margin, Microsoft or Meta? Show up to eight quarters.", "rank_level", "max"),
    ],
)
def test_ranking_is_read_from_the_sentence_that_asks_for_it(question, goal, order):
    intent = parse(question)
    assert (intent.status, intent.goal, intent.order) == ("ok", goal, order)


def test_at_least_is_not_a_size():
    assert parse("Compare net margin for Meta and Microsoft, at least over the last four quarters").goal == "describe"


@pytest.mark.parametrize(
    ("scope", "kind"),
    [
        ("this quarter", "fiscal_year"),
        ("this year", "latest_quarter"),
        ("in the latest quarter and the last eight quarters", "latest_quarter"),
        ("this fiscal year", "ttm"),
    ],
)
def test_selected_window_must_fit_the_words(scope, kind):
    question = f"Who has the highest operating margin {scope}, Meta or Alphabet?"
    assert parse(question, window=Window(kind=kind)).status == "clarify"


@pytest.mark.parametrize("question", ["for the previous quarter", "this fiscal year", "in the previous period"])
def test_every_offered_window_is_accepted(question):
    question = f"Who had the highest operating margin {question}, Microsoft or Meta?"
    options = parse(question).options
    assert options
    for kind in options:
        assert parse(question, window=Window(kind=kind)).status == "ok"


@pytest.mark.parametrize(
    ("period", "kind"),
    [
        ("last 12 months", "ttm"),
        ("trailing 12 months", "ttm"),
        ("most recent fiscal quarter", "latest_quarter"),
        ("most recent quarter", "latest_quarter"),
        ("latest fiscal year versus the previous year", "fiscal_year"),
        ("latest four quarters versus the preceding four", "ttm"),
    ],
)
def test_common_periods_in_an_unranked_question(period, kind):
    intent = parse(f"Compare net margin and capex for Microsoft and Meta over the {period}")
    assert (intent.status, intent.goal, intent.window.kind) == ("ok", "describe", kind)


@pytest.mark.parametrize(
    "question",
    [
        # A size that does not belong to the change cannot rank it.
        "Who has the highest revenue, Microsoft or Meta, and how much has it grown?",
        "Tell me how revenue has grown at Microsoft and Meta, and who has the highest revenue.",
        "Whose revenue has grown to the largest, Microsoft or Meta?",
        "Whose operating margin fell to the lowest level, Alphabet or Meta?",
        "Microsoft and Meta both grew revenue. Which is larger?",
        "Who has the highest revenue and is it growing, Microsoft or Meta?",
        "Who has the highest revenue, and why did it increase, Microsoft or Meta?",
        "Who has the highest revenue, Microsoft or Meta; is it growing?",
        "Who has the largest revenue and the fastest growth, Microsoft or Meta?",
        "Is Microsoft's revenue higher than Meta's and growing faster?",
        "Revenue rose at both Microsoft and Meta. Who has the highest?",
        # A change in growth is not growth.
        "Whose revenue growth improved the most, Alphabet or Meta?",
        "Who had the largest increase in revenue growth, Alphabet or Meta?",
        # Higher than before is a change.
        "Whose revenue is higher year over year, Microsoft or Meta?",
        "Whose revenue is higher versus the prior period, Microsoft or Meta?",
        "Whose revenue is higher than in the previous four quarters, Microsoft or Meta?",
        "In the latest quarter, whose revenue is higher versus a year ago, Microsoft or Meta?",
        # Words that would change the question.
        "Who led on operating margin in most of the last eight quarters, Microsoft or Meta?",
        "What is each company's highest operating margin over the last eight quarters, Microsoft or Meta?",
        "Is the difference in operating margin larger at Microsoft or Meta?",
        "Is the revenue difference between Microsoft and Meta larger over the last four quarters?",
        "How many of the last eight quarters did Microsoft lead Meta on operating margin?",
        "Is Meta's revenue higher than it was over the last four quarters, or Microsoft's?",
        "Compare revenue in the second to last quarter for Microsoft and Meta",
        "Who increased revenue the most while Microsoft cut capex, Alphabet or Meta?",
    ],
)
def test_size_and_change_must_belong_together(question):
    assert parse(question).status == "clarify"


@pytest.mark.parametrize(
    "question",
    [
        "Apart from Microsoft, who has the highest operating margin, Meta or Alphabet?",
        "Who has the highest Windows revenue, Microsoft or Apple?",
        "Who has the best capex efficiency, Microsoft or Meta?",
        "Who has the highest data revenue, Microsoft or Meta?",
    ],
)
def test_qualifiers_are_not_dropped(question):
    assert parse(question).status == "unsupported"


@pytest.mark.parametrize(
    ("question", "goal", "order"),
    [
        ("Break down operating margin for Microsoft and Meta. Who is highest?", "rank_level", "max"),
        ("Line up Microsoft and Meta by revenue, highest first", "rank_level", "max"),
        ("What led operating margin to fall at Microsoft and Meta?", "describe", "max"),
        ("First, who has the highest revenue, Microsoft or Meta?", "rank_level", "max"),
        ("Whose revenue growth is highest, Microsoft or Meta?", "rank_change", "max"),
        ("Which had the fastest growing revenue, Microsoft or Meta?", "rank_change", "max"),
        ("Rank Microsoft and Meta by operating margin decline, smallest first", "rank_change", "max"),
        ("Which company increased net margin while cutting capex, Microsoft or Meta?", "rank_change", "max"),
        ("Who improved net margin the most, Microsoft or Meta, and why did it rise?", "rank_change", "max"),
    ],
)
def test_direct_wording_is_still_understood(question, goal, order):
    intent = parse(question)
    assert (intent.status, intent.goal, intent.order) == ("ok", goal, order)


def test_break_down_still_explains():
    assert parse("Break down operating margin for Microsoft and Meta").goal == "explain_difference"


@pytest.mark.parametrize(
    "question",
    [
        # The measure stands on its own beside a change, so either could be ranked.
        "Rank Microsoft and Meta by revenue and explain the change",
        "Rank Microsoft and Meta by revenue, highest first, and explain the growth",
        "Compare Microsoft and Meta by revenue, largest first, and tell me how much it grew",
        "Rank Microsoft and Meta by revenue and tell me which is growing fastest",
        "Who leads on revenue, and what was the growth, Microsoft or Meta?",
        "Who leads on revenue and revenue growth, Microsoft or Meta?",
        "Compare revenue for Microsoft and Meta and explain the growth. Who is highest?",
        "Show revenue and revenue growth for Microsoft and Meta. Which is bigger?",
        "What drove the increase in revenue at Microsoft and Meta? Which is larger?",
        "Who had the highest revenue during the period of growth, Microsoft or Meta?",
        "Which growing company made the most revenue, Microsoft or Meta?",
        "Explain the fall in operating margin at Alphabet and Meta. Who has the lowest?",
        "Who has the lowest operating margin as a result of the decline, Alphabet or Meta?",
        "How much did the lowest operating margin fall, Alphabet or Meta?",
        "Did the company with the highest revenue increase it, Microsoft or Meta?",
        "How many times did Microsoft increase capex the most versus Meta?",
        # A change in growth.
        "Rank Alphabet and Meta by improvement in revenue growth",
        "Which company improved revenue growth while raising capex, Alphabet or Meta?",
        "Who leads on revenue growth improvement, Alphabet or Meta?",
        # The size describes something other than a company.
        "What was the biggest driver of operating margin decline at Microsoft and Meta?",
        "Which cost line reduced operating margin the most at Microsoft and Meta?",
        "Which of the last eight quarters had the highest revenue at Microsoft and Meta?",
        # An earlier period.
        "Whose revenue is higher than its previous four quarters, Microsoft or Meta?",
        "Whose revenue is highest versus the prior period, Microsoft or Meta?",
        # Conditions that name a company or ask a second question.
        "Who grew revenue the most despite Microsoft's capex increase, Meta or Alphabet?",
        "Who has the highest operating margin, Microsoft or Meta, and also did capex fall?",
    ],
)
def test_a_measure_beside_a_change_is_ambiguous(question):
    assert parse(question).status == "clarify"


@pytest.mark.parametrize(
    ("question", "goal", "metric"),
    [
        ("Who grew revenue at the highest rate, Microsoft or Meta?", "rank_change", "revenue"),
        ("Which grew revenue at a higher rate, Microsoft or Meta?", "rank_change", "revenue"),
        ("On revenue growth, which is better, Microsoft or Meta?", "rank_change", "revenue"),
        ("Compare revenue growth for Microsoft and Meta and tell me who is highest", "rank_change", "revenue"),
        ("Was the increase in capex at Microsoft or Meta larger?", "rank_change", "capital_expenditure"),
        ("Is revenue growth at Microsoft or Meta higher?", "rank_change", "revenue"),
        ("What is the revenue growth of Microsoft and Meta, and which is higher?", "rank_change", "revenue"),
        ("How fast did Microsoft and Meta grow revenue, and who was fastest?", "rank_change", "revenue"),
        ("How much faster is Meta growing revenue than Microsoft?", "rank_change", "revenue"),
        ("Did operating margin at Alphabet or Meta fall the most?", "rank_change", "operating_margin"),
        ("Compare revenue for Microsoft and Meta and tell me which grew fastest", "rank_change", "revenue"),
        ("Compare revenue for Microsoft and Meta. Who had the strongest growth?", "rank_change", "revenue"),
        ("Rank each company by operating margin: Microsoft, Meta and Alphabet", "rank_level", "operating_margin"),
        ("Show each company's revenue and tell me who is highest: Microsoft, Meta", "rank_level", "revenue"),
        ("How many times larger is Microsoft's revenue than Costco's?", "rank_level", "revenue"),
        ("Who has the highest net margin, Apple or Meta? What is the strongest evidence?", "rank_level", "net_margin"),
    ],
)
def test_plain_growth_and_level_questions_are_answered(question, goal, metric):
    intent = parse(question)
    assert (intent.status, intent.goal, intent.objective) == ("ok", goal, metric)


@pytest.mark.parametrize(
    ("question", "goal", "kind"),
    [
        ("Rank each company by revenue over the last four quarters: Apple, Meta and Costco", "rank_level", "ttm"),
        ("Which of Microsoft and Meta had the highest revenue over the last four quarters?", "rank_level", "ttm"),
        (
            "Which of Costco and Walmart had the higher gross margin in the latest fiscal year?",
            "rank_level",
            "fiscal_year",
        ),
        (
            "Which of these had the highest net margin in the latest quarter: Apple or Meta?",
            "rank_level",
            "latest_quarter",
        ),
        (
            "Which of Alphabet or Meta improved net margin the most over the last eight quarters?",
            "rank_change",
            "two_ttm",
        ),
        ("Compare revenue for Microsoft and Meta. Whose growth is highest?", "rank_change", "two_ttm"),
        ("How much did revenue grow at Microsoft and Meta, and who had the larger increase?", "rank_change", "two_ttm"),
        ("How much has capex risen at Apple and Meta, and whose increase was largest?", "rank_change", "two_ttm"),
        ("Who has the highest net margin, and what is the biggest reason, Apple or Meta?", "rank_level", "two_ttm"),
    ],
)
def test_common_ranking_questions_are_answered(question, goal, kind):
    intent = parse(question)
    assert (intent.status, intent.goal, intent.window.kind) == ("ok", goal, kind)


@pytest.mark.parametrize(
    "question",
    [
        # Most of the growth is a share of it.
        "What drove most of the revenue growth at Microsoft and Meta?",
        "What explains most of the decline in operating margin at Microsoft and Meta?",
        # The size of a company is not the size of a change.
        "Which company is bigger, and what is its revenue growth, Microsoft or Meta?",
        "Compare revenue growth for Microsoft and Meta. Which company is larger?",
        "Does the larger company have faster revenue growth, Microsoft or Meta?",
        # A change in growth, asked in two steps.
        "Compare revenue growth for Alphabet and Meta. Which improved the most?",
        "Compare revenue growth at Alphabet and Meta: which improved the most?",
        # An explanation is not a ranking.
        "What drove revenue higher at Microsoft and Meta?",
        "What is the best explanation for the operating margin decline at Microsoft and Meta?",
        "What most explains the increase in capex at Alphabet and Meta?",
        # An earlier period, or a change that only selects companies or dates.
        "Who had the highest revenue versus the preceding four quarters, Microsoft or Meta?",
        "With revenue up at Microsoft and Meta, who has the most?",
        "Which company with growing revenue has the most, Microsoft or Meta?",
        "Over the period of revenue growth, who was largest, Microsoft or Meta?",
    ],
)
def test_size_of_something_else_needs_clarification(question):
    assert parse(question).status == "clarify"
