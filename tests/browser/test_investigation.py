"""Exercise stored investigations in the standalone Chromium view."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from qfin_agent.demo import APPLE_AS_OF, PORTFOLIO, Demo, replay_time
from qfin_agent.policy import PolicyConfig
from qfin_agent.report import to_html
from qfin_agent.runs import InvestigationRequest
from qfin_agent.service import counterfactual
from qfin_agent.workspace import open_store

expect = pytest.importorskip("playwright.sync_api").expect
pytestmark = pytest.mark.browser
QUESTION = (
    "Apple's quarterly operating income fell. Did its operating margin also decline? Check the nine-month figure, "
    "explain the difference, and challenge the claim that lower R&D spending caused the quarterly result."
)


@pytest.fixture(scope="module")
def demo(tmp_path_factory: pytest.TempPathFactory) -> Demo:
    folder = tmp_path_factory.mktemp("investigations")
    store = open_store(folder)
    # A concise segment disclosure outranks the longer consolidated passage for the first search.
    filing = store.document("LARKFIELD-2025Q2-v1")
    doc_id = "LARKFIELD-SEGMENT"
    passage = filing.passages[1].model_copy(
        update={
            "doc_id": doc_id,
            "passage_id": doc_id + "#p1",
            "section": "Segment margins",
            "text": "Services operating margin declined in Q2 2025 due to hiring.",
        }
    )
    store.add_document(
        filing.model_copy(update={"doc_id": doc_id, "family_id": doc_id, "facts": [], "passages": [passage]})
    )
    store.close()
    demo = Demo(folder)

    def record(label: str, question: str, as_of: str, **kwargs):
        request = InvestigationRequest(question=question, as_of=as_of, **kwargs)
        result, _ = asyncio.run(demo.service.investigate(request))
        return demo.keep("Investigations", label, result)

    record("Quarter and year to date", QUESTION, APPLE_AS_OF)
    base = record(
        "Segment review",
        "Why did Larkfield's operating margin decline in Q2 2025?",
        replay_time("16:08"),
        portfolio=PORTFOLIO,
        portfolio_as_of=replay_time("16:00"),
        proposed_weight=0.20,
    )
    demo.records.append(counterfactual(base, PolicyConfig(max_position_weight=0.25)))
    record("Missing provider", "Did Apple's quarterly operating margin rise?", APPLE_AS_OF, mode="model")
    record("Before release", "Did Larkfield's operating margin decline in Q2 2025?", replay_time("16:06"))
    (folder / "index.html").write_text(to_html(demo.entries, demo.records), "utf-8")
    return demo


def test_reviewed_answer_and_primary_evidence_with_keyboard(page) -> None:
    expect(page.locator(".eyebrow")).to_contain_text("Recorded investigation · Offline rules")
    expect(page.get_by_role("heading", level=1)).to_contain_text("29.98")
    expect(page.locator(".pair")).to_contain_text("\u2212135.48")
    findings = page.locator(".finding")
    quarterly = findings.filter(has_text="29.98").filter(has_text="Operating margin").first
    source = quarterly.get_by_role("button")
    source.focus()
    page.keyboard.press("Enter")
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("22,998")
    expect(dialog).to_contain_text("81,797")
    expect(dialog).to_contain_text("2023-07-01")
    expect(dialog).to_contain_text("2022-06-25")
    assert dialog.get_by_role("link").first.get_attribute("href").startswith("https://www.sec.gov/")
    page.keyboard.press("Escape")
    expect(source).to_be_focused()
    findings.filter(has_text="126.00").get_by_role("button").click()
    expect(dialog).to_contain_text("36,413")
    expect(dialog).to_contain_text("13,415")
    dialog.get_by_role("button", name="Close").click()
    findings.filter(has_text="Premise rejected").get_by_role("button").click()
    expect(dialog).to_contain_text("The growth in research and development")
    expect(dialog).to_contain_text("page 18")
    expect(dialog).to_contain_text("headcount-related expenses")
    page.keyboard.press("Escape")


def test_review_and_revision_preserve_provenance_and_keep_policy_separate(page, demo: Demo) -> None:
    page.get_by_role("navigation").get_by_role("button", name="Segment review").click()
    assert page.url.endswith("#" + demo.records[1].run_id)
    page.reload()
    expect(page.get_by_role("heading", name="Exposure: Blocked by policy")).to_be_visible()
    expect(page.get_by_role("main")).to_contain_text("launch costs", use_inner_text=True)
    expect(page.get_by_role("main")).not_to_contain_text("due to hiring", use_inner_text=True)
    expect(page.locator(".finding").filter(has_text="due to hiring")).to_have_count(0)
    timeline = page.locator(".timeline")
    timeline.locator("summary").focus()
    page.keyboard.press("Space")
    expect(timeline).to_contain_text("Disclosure analyst")
    expect(timeline).to_contain_text("Independent reviewer")
    expect(timeline).to_contain_text("Disputed claim")
    expect(timeline).to_contain_text("company-wide")
    expect(timeline).to_contain_text("Revised claim")
    expect(timeline).to_contain_text("launch costs")
    timeline.get_by_role("checkbox").check()
    expect(timeline.get_by_role("listitem")).to_have_count(2)
    timeline.locator("li").filter(has_text="Disputed claim").get_by_role("button").click()
    expect(page.get_by_role("dialog")).to_contain_text("due to hiring")
    page.keyboard.press("Escape")
    before = page.locator(".finding").all_text_contents()
    page.get_by_role("radio", name="25% (scenario)").check()
    expect(page.get_by_role("heading", name="Exposure: Within policy")).to_be_visible()
    assert page.locator(".finding").all_text_contents() == before


def test_fallback_and_unavailable_evidence_are_visible(page) -> None:
    nav = page.get_by_role("navigation")
    nav.get_by_role("button", name="Missing provider").click()
    expect(page.locator(".eyebrow")).to_contain_text("Model fallback")
    expect(page.get_by_role("main")).to_contain_text("provider")
    nav.get_by_role("button", name="Before release").click()
    expect(page.get_by_role("main")).to_contain_text("No eligible evidence")
    expect(page.get_by_role("main")).not_to_contain_text("LARKFIELD-2025Q2")
    expect(page.locator(".finding")).to_have_count(0)


@pytest.mark.parametrize("width", [320, 414, 780])
def test_timeline_and_sources_fit_narrow_screens(page, width: int) -> None:
    page.set_viewport_size({"width": width, "height": 740})
    page.locator(".timeline summary").click()
    assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
    page.locator(".finding").first.get_by_role("button").click()
    assert page.get_by_role("dialog").evaluate("d => d.scrollWidth <= d.clientWidth")
    page.keyboard.press("Escape")
    page.locator(".finding").filter(has_text="126.00").get_by_role("button").click()
    expect(page.get_by_role("dialog").get_by_role("img")).to_be_visible()
    assert page.get_by_role("dialog").evaluate("d => d.scrollWidth <= d.clientWidth")
    page.keyboard.press("Escape")
    assert not any(x in page.get_by_role("main").inner_text() for x in ("undefined", "NaN", "[object", "null"))


@pytest.mark.parametrize(("mode", "label"), [("live", "Live model"), ("scripted", "Scripted provider")])
def test_saved_provider_labels_and_hostile_content(page, demo: Demo, tmp_path: Path, mode, label) -> None:
    # Mutate a stored record for rendering only. No calls to a provider.
    attack = '</script><img src=x onerror="document.title=1"><script>document.title=2</script>'
    run = demo.records[0]
    x = run.investigation
    hostile = x.model_copy(
        update={
            "mode": mode,
            "events": [e.model_copy(update={"detail": attack}) for e in x.events],
            "sources": [s.model_copy(update={"text": attack}) for s in x.sources],
        }
    )
    path = tmp_path / "hostile.html"
    path.write_text(to_html(demo.entries[:1], [run.model_copy(update={"investigation": hostile})]))
    page.goto(path.as_uri())
    expect(page.locator(".eyebrow")).to_contain_text("Recorded investigation · " + label)
    page.locator(".timeline summary").click()
    expect(page.locator(".timeline")).to_contain_text(attack)
    page.locator(".finding").first.get_by_role("button").click()
    expect(page.get_by_role("dialog")).to_contain_text(attack)
    assert page.title() == "QFin analyst view"
    assert page.locator("img").count() == 0
