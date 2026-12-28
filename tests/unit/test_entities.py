from qfin_agent.comparison.entities import resolve
from qfin_agent.financials.contracts import Entity


def test_distinct_companies_and_false_friends():
    def entity(name, *symbols):
        return Entity(
            cik=100,
            issuer_id=symbols[0],
            name=name,
            tickers=list(symbols),
            aliases=[],
            sic=None,
            fiscal_year_end="",
            template="general",
        )

    companies = [entity("Alphabet", "GOOGL", "GOOG"), entity("Costco", "COST"), entity("Meta", "META")]
    assert resolve("GOOGL, GOOG, Google, Facebook", companies).matches == ["GOOGL", "META"]
    assert not resolve("meta-analysis of cost structure and target margin", companies).matches
    assert resolve("COST and Silver Lake", companies).matches == ["COST"]
    assert resolve("Silver Lake", [entity("Silver", "A"), entity("Silver Lake", "B")]).matches == ["B"]
    assert resolve("Silver", [entity("Silver", "A"), entity("Silver", "B")]).ambiguities == ["Silver"]
