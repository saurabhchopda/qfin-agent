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
