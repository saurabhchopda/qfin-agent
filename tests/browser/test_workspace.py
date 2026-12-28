"""Use real local HTTP, including exported files with all network access denied."""

import re

import pytest

from qfin_agent.comparison.contracts import ComparisonRecord
from qfin_agent.comparison.demo import scenarios
from qfin_agent.comparison.ranking import display
from qfin_agent.demo import Demo

pytestmark = pytest.mark.browser


@pytest.fixture(scope="module")
def demo(tmp_path_factory) -> Demo:
    demo = Demo(tmp_path_factory.mktemp("demo"))
    demo.run()
    return demo


@pytest.fixture
def workspace(browser, workspace_url):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)

    def local(route):
        if route.request.url.startswith((workspace_url + "/", "file:")):
            route.continue_()
        else:
            errors.append(route.request.url)
            route.abort()

    page.route("**/*", local)
    page.goto(workspace_url)
    page.wait_for_selector("#selected button")
    yield page
    page.close()
    assert errors == []


def ask(page, question, day="2026-12-27"):
    page.fill("#question", question)
    page.fill("#as-of", day)
    with page.expect_response(lambda r: r.url.endswith("/v1/comparisons")) as result:
        page.click("button[type=submit]")
    record = ComparisonRecord.model_validate(result.value.json()["record"])
    page.get_by_text(record.comparison_id, exact=False).first.wait_for()
    assert page.locator(".result-head h2").inner_text() == record.conclusion.headline
    return record


@pytest.mark.parametrize("index", range(5))
def test_offline_scenarios(workspace, index):
    page = workspace
    req = scenarios()[index]
    r = ask(page, req.question, "2024-01-01" if index == 3 else "2026-12-27")
    assert r.status == ("answered" if index < 4 else "abstain")
    assert r.conclusion.kind == ["leader", "split", "descriptive", "leader", "insufficient"][index]
    assert page.url.endswith("#/c/" + r.comparison_id)
    if index == 4:
        assert page.locator("#result table").count() == 0
        page.locator("#result .actions button").first.click()
        page.locator("#result table").first.wait_for()
        return
    values = {
        display(c.value, c.unit, signed=c.basis in {"change", "endpoint", "yoy"}).replace("x", "\u00d7")
        for c in r.cells
        if c.value is not None and c.unit != "USD"
    }
    for value in page.locator("#result > .table-wrap button.value").all_text_contents():
        if "$" not in value:
            assert value in values
    if index == 0:
        assert r.conclusion.strength == "definition_dependent"
        page.locator("#result button.value").first.click()
        assert page.locator("dialog[open] a.source").count() > 0
        page.keyboard.press("Escape")
        page.wait_for_selector("button.value:focus")
        page.get_by_text("Quarterly data and year-over-year changes", exact=True).click()
        page.locator(".visual table .value").first.click()
        assert len(set(page.locator("dialog a.source").all_text_contents())) >= 2
        page.keyboard.press("Escape")
    if index == 2:
        page.select_option('[aria-label="Margin bridge"]', index=2)
        assert "SG&A" in page.locator(".visual").last.inner_text()
        assert "22 days" in page.locator(".challenge").inner_text()


@pytest.mark.parametrize(("width", "theme"), [(390, "light"), (390, "dark"), (1280, "dark"), (1280, "light")])
def test_workspace_and_export(workspace, tmp_path, width, theme):
    page = workspace
    page.set_viewport_size({"width": width, "height": 900})
    page.emulate_media(color_scheme=theme)
    r = ask(page, scenarios()[0].question)

    def fits():
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")

    fits()
    with page.expect_download() as download:
        page.get_by_text("Export HTML").click()
    file = tmp_path / "report.html"
    download.value.save_as(file)
    for view, marker in [("companies", "summary"), ("metrics", "article"), ("library", "a")]:
        page.click(f'nav a[href="#/{view}"]')
        page.wait_for_selector(f"#browse {marker}")
        fits()
    page.locator("#browse input").fill("Alphabet")
    page.locator("#browse a").first.click()
    page.wait_for_url(re.compile(r".*#/c/cmp-.*"))
    page.wait_for_selector(".result-head")
    outgoing = []
    page.on("request", lambda req: outgoing.append(req.url))
    page.goto(file.as_uri())
    assert page.locator(".result-head h2").inner_text() == r.conclusion.headline
    fits()
    assert outgoing == [file.as_uri()]


def test_keyboard_gap_and_clarification(workspace):
    page = workspace
    assert ask(page, "Compare Apple and Microsoft").status == "clarify"
    r = ask(page, "Compare inventory turnover for Apple and Microsoft.")
    assert any(c.gap for c in r.cells)
    gap = page.locator(".gap").first
    gap.focus()
    page.keyboard.press("Enter")
    dialog = page.locator("dialog[open]")
    assert gap.get_attribute("title") in dialog.inner_text()
    page.keyboard.press("Escape")
    page.wait_for_selector(".gap:focus")


def test_untrusted_passage_is_inert(workspace):
    page = workspace
    text = '<img src="https://outside.invalid/" onerror="alert(1)">'

    def inject(route):
        response = route.fetch()
        body = response.json()
        record = body["record"]
        record["claims"].append(dict(kind="commentary", text=text, status="related", passage_ids=["test"]))
        record["passages"]["test"] = dict(
            issuer_id="TEST",
            period_end="2025-01-01",
            form="10-K",
            accession="example",
            url="javascript:alert(1)",
            available_at="2025-01-01",
        )
        route.fulfill(response=response, json=body)

    page.route("**/v1/comparisons", inject)
    page.click("button[type=submit]")
    page.locator("blockquote").wait_for()
    assert text in page.locator("blockquote").inner_text()
    assert not page.locator("blockquote img, blockquote a[href]").count()


def test_extra_week_growth_has_its_own_visible_trace(workspace):
    from qfin_agent.comparison.report import to_markdown

    record = ask(workspace, "Compare revenue growth for Apple and Microsoft", "2024-02-15")
    change = next(c for c in record.cells if c.issuer_id == "AAPL" and c.basis == "change")
    key = next(f.split(":")[1] for f in change.flags if f.startswith("per_week_growth:"))
    adjusted = display(record.nodes[key].value, "fraction", signed=True)
    markdown = to_markdown(record)
    assert "Growth per week" in markdown
    assert adjusted in markdown
    control = workspace.locator("#result button.weekly").first
    assert control.inner_text() == adjusted
    control.click()
    assert "per week" in workspace.locator("dialog.trace").inner_text().lower()
    assert workspace.locator("dialog.trace a.source").count() >= 2
