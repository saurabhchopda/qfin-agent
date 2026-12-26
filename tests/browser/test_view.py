"""Drives the rendered analyst page in Chromium. Skipped when no browser is installed."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from qfin_agent.demo import Demo
from qfin_agent.report import ViewEntry, to_html

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect
pytestmark = pytest.mark.browser


def _chromium(playwright: sync_api.Playwright):
    try:
        return playwright.chromium.launch()
    except sync_api.Error:
        found = sorted((Path.home() / ".cache/ms-playwright").glob("chromium-*/chrome-linux*/chrome"))
        if not found:
            pytest.skip("Chromium is not installed")
        return playwright.chromium.launch(executable_path=found[-1])


@pytest.fixture(scope="module")
def demo(tmp_path_factory: pytest.TempPathFactory) -> Demo:
    demo = Demo(tmp_path_factory.mktemp("demo"))
    demo.run()
    return demo


@pytest.fixture(scope="module")
def browser(demo: Demo):  # noqa: ARG001 - Playwright's event loop must start after the demo has used asyncio.run.
    with sync_api.sync_playwright() as playwright:
        chromium = _chromium(playwright)
        yield chromium
        chromium.close()


@pytest.fixture
def page(browser, demo: Demo):
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    problems: list[str] = []
    page.on("pageerror", lambda e: problems.append(str(e)))
    page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    page.on("request", lambda r: problems.append(r.url) if not r.url.startswith("file:") else None)
    page.goto((demo.folder / "index.html").as_uri())
    yield page
    page.close()
    assert problems == []


def _open(page, label: str) -> None:
    page.get_by_role("navigation").get_by_role("button", name=label, exact=True).click()


def test_quarter_shows_both_answers_and_reconciled_bridge(page) -> None:
    expect(page.get_by_role("heading", level=1)).to_contain_text("improved by 29.98 basis points")
    expect(page.locator(".pair")).to_contain_text("+29.98")
    expect(page.locator(".pair")).to_contain_text("\u2212135.48")
    label = page.get_by_role("img").get_attribute("aria-label")
    assert re.search(r"\+126\.\d+ .*\u221296\.\d+ .*Operating margin: \+29\.98", label)


def test_source_cell_opens_original_evidence_with_the_keyboard(page) -> None:
    page.get_by_role("button", name="22,998", exact=True).focus()
    page.keyboard.press("Enter")
    dialog = page.get_by_role("dialog")
    expect(dialog).to_contain_text("Operating income: 22,998")
    expect(dialog).to_contain_text("0000320193-23-000077")
    expect(dialog).to_contain_text("Reconstructed public")
    assert dialog.get_by_role("link").first.get_attribute("href").startswith("https://www.sec.gov/Archives/")
    page.keyboard.press("Escape")
    expect(dialog).to_be_hidden()


def test_cap_toggle_switches_between_recorded_and_child_run(page) -> None:
    _open(page, "Raise to 20%")
    expect(page.get_by_role("heading", name="Exposure: Blocked by policy")).to_be_visible()
    headline = page.get_by_role("heading", level=1).inner_text()
    page.get_by_role("radio", name="15% (recorded)").focus()
    page.keyboard.press("ArrowDown")
    expect(page.get_by_role("heading", name="Exposure: Within policy")).to_be_visible()
    expect(page.get_by_role("radio", name="25% (scenario)")).to_be_focused()
    expect(page.locator("tr.changed")).to_have_count(1)
    expect(page.locator("tr.changed")).to_contain_text("Position cap")
    expect(page.locator("main")).to_contain_text("max position weight, 15% to 25%")
    assert page.get_by_role("heading", level=1).inner_text() == headline


def test_revisions_can_be_compared(page) -> None:
    _open(page, "16:08")
    page.get_by_label("Compare this run with").select_option(label="16:22")
    changed = page.locator("tr.changed")
    expect(changed.filter(has_text="Operating income")).to_contain_text("22.5 (LARKFIELD-2025Q2-v2)")
    expect(changed.filter(has_text="Net sales")).to_have_count(0)


def test_abstention_and_provider_failure_are_visible(page) -> None:
    _open(page, "16:06")
    expect(page.get_by_role("heading", level=1)).to_have_text("I can't answer yet.")
    expect(page.locator("main")).not_to_contain_text("LARKFIELD-2025Q2")
    _open(page, "Model outage (simulated)")
    expect(page.get_by_role("status")).to_contain_text("The model did not respond.")
    expect(page.get_by_role("status")).to_contain_text("after 2 attempts")
    expect(page.locator(".pair")).to_contain_text("\u2212200.00")


def test_forecast_names_its_model_and_says_when_it_is_unavailable(page) -> None:
    _open(page, "31 July, model rolled back")
    forecast = page.locator("section", has=page.get_by_role("heading", name="Five-session volatility"))
    expect(forecast).to_contain_text("% annualized.")
    expect(forecast).to_contain_text("ridge-20141231-")
    expect(forecast).to_contain_text("This is not the portfolio in the exposure check.")
    expect(forecast).to_contain_text("fictional scenario")
    _open(page, "8 August, stale prices")
    expect(forecast).to_contain_text("Unavailable. The price feed is stale")
    expect(forecast.get_by_role("table")).to_have_count(0)


def test_no_run_shows_placeholder_text(page) -> None:
    buttons = page.get_by_role("navigation").get_by_role("button")
    for index in range(buttons.count()):
        buttons.nth(index).click()
        assert not re.search(r"\bnull|undefined|NaN|\[object", page.locator("main").inner_text())


@pytest.mark.parametrize("width", [380, 720])
def test_no_sideways_scroll_on_narrow_screens(page, width: int) -> None:
    page.set_viewport_size({"width": width, "height": 800})
    for label in ("Quarter", "Raise to 20%"):
        _open(page, label)
        assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")


def test_hostile_text_is_displayed_not_executed(browser, demo: Demo, tmp_path: Path) -> None:
    attack = "</script><img src=x onerror=\"document.title='owned'\"><script>document.title='owned'</script>"
    run = demo.records[0]
    passage = run.narrative.passages[0].model_copy(update={"text": attack})
    hostile = run.model_copy(
        update={
            "answer": run.answer.model_copy(update={"headline": attack}),
            "narrative": run.narrative.model_copy(update={"passages": [passage]}),
        }
    )
    target = tmp_path / "x.html"
    target.write_text(to_html([ViewEntry(group=attack, label=attack, run_id=run.run_id)], [hostile]))
    page = browser.new_page()
    page.goto(target.as_uri())
    expect(page.get_by_role("heading", level=1)).to_have_text(attack)
    assert page.title() == "QFin analyst view"
    assert page.locator("img").count() == 0
    page.close()
