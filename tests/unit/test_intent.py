import random
import string

import pytest

from qfin_agent.comparison.contracts import ComparisonRequest, Window
from qfin_agent.comparison.intent import interpret, resolve_as_of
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
