import hashlib
from pathlib import Path

import pytest

from qfin_agent.financials.sections import ExtractionError, extract_mda, to_passages

FIXTURES = Path(__file__).parents[1] / "fixtures" / "filings"


@pytest.mark.parametrize(("name", "form"), [("quarterly", "10-Q"), ("annual", "10-K"), ("missing-next", "10-Q/A")])
def test_section_boundaries(name, form):
    template = (FIXTURES / f"{name}.html").read_text()
    paragraphs = "<p>Our consolidated sales rose as a result of higher demand from existing customers.</p>" * 52
    sections = extract_mda(template.replace("{{prose}}", paragraphs), form)
    rows = to_passages(sections, "example")
    text = " ".join(r.text for r in rows)
    assert "higher demand" in text
    assert not any(s in text for s in ("out of scope", "hidden", "TOC only", "nested", "excluded row", "<ix:"))
    assert all(len(r.text.split()) <= 180 for r in rows)
    assert rows == to_passages(sections, "example")
    for i, row in enumerate(rows, 1):
        assert row.passage_id == f"example#mda-{i}@mda-1"
        assert row.text_sha256 == hashlib.sha256(row.text.encode()).hexdigest()
    if name == "quarterly":
        assert "17%" in text
        assert "Operating costs" in rows[0].headings
        assert "Research and development" not in rows[0].text
    if name == "annual":
        assert "Regional segment" in rows[0].headings


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("<p>We discuss Item 2 here.</p>" * 150, "MDA_NOT_FOUND"),
        ("<p>Item 2. Management's Discussion</p> <p>Very short.</p>", "MDA_TOO_SHORT"),
        ("<h1>Item 2. Properties</h1>" + "<p>irrelevant text</p>" * 350, "MDA_NOT_FOUND"),
    ],
)
def test_no_whole_filing_fallback(text, code):
    with pytest.raises(ExtractionError, match=code):
        extract_mda(text, "10-Q")


def test_repeated_page_header_does_not_end_the_section():
    prose = "<p>Revenue increased with unit sales and volume in the current quarter.</p>" * 50
    text = (
        "<h2>Item 2. Management's Discussion and Analysis</h2>"
        + prose
        + "<p>Item 2</p><h3>Operating costs</h3><p>Cost of revenue fell.</p>"
        + "<p>Item 3, 4</p><p>Outside the discussion.</p>"
    )
    rows = to_passages(extract_mda(text, "10-Q"), "fixture")
    assert rows[-1].text == "Cost of revenue fell."


def test_disclosure_capture_and_offline_recovery(tmp_path):
    from datetime import UTC, datetime, timedelta

    import httpx

    from qfin_agent.financials.contracts import FilingRef
    from qfin_agent.financials.disclosures import disclosure_batch
    from qfin_agent.financials.edgar import ArchiveClient
    from qfin_agent.sec import SecError

    as_of = datetime(2025, 1, 1, tzinfo=UTC)
    filings = [
        FilingRef(
            cik=123,
            accession=f"100-{i}",
            form="10-Q",
            period_end=as_of.date() - timedelta(days=i * 91),
            filed_on=as_of.date(),
            accepted_at=as_of,
            available_at=as_of,
            primary_document="test.htm",
        )
        for i in range(9)
    ]
    calls = []

    def reply(req):
        calls.append(req.url.path)
        return httpx.Response(200, text="<p>Missing section</p>")

    with httpx.Client(transport=httpx.MockTransport(reply)) as http:
        client = ArchiveClient("synthetic", tmp_path, client=http, sleep=lambda _: None)
        batch = disclosure_batch(client, tmp_path, 123, filings)
        assert len(calls) == 8
        assert len(batch.findings) == 8
        assert batch == disclosure_batch(None, tmp_path, 123, filings)
        assert not batch.passages
        other = tmp_path / "discard"
        disclosure_batch(client, other, 123, filings, discard_html=True)
        assert not other.exists()
        with pytest.raises(SecError, match="missing"):
            disclosure_batch(None, other, 123, filings)
