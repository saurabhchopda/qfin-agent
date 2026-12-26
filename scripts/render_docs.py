"""Write the example shown on GitHub from real demo runs.

uv run python scripts/render_docs.py            # docs/example.md and the README images (needs Chromium)
uv run python scripts/render_docs.py --check    # fail if docs/example.md is out of date
"""

from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

from qfin_agent.config import configure_logging
from qfin_agent.demo import APPLE, EXPOSURE, REPLAY, Demo
from qfin_agent.report import to_markdown
from qfin_agent.runs import RunRecord

DOCS = Path(__file__).resolve().parent.parent / "docs"


def example(demo: Demo) -> str:
    by_id = {r.run_id: r for r in demo.records}
    runs = {(e.group, e.label): by_id[e.run_id] for e in demo.entries}
    base = runs[(EXPOSURE, "Raise to 20%")]
    child = next(r for r in demo.records if r.parent_run_id == base.run_id)

    def block(title: str, run: RunRecord) -> list[str]:
        asked = f"_“{run.request.question}” asked as of {run.request.as_of:%Y-%m-%d %H:%M}Z_"
        return [f"## {title}", "", asked, "", to_markdown(run).replace("\n### ", "\n#### ")]

    replay = ["| New York time | Answer |", "|---|---|"]
    replay += [
        f"| {e.label} | {by_id[e.run_id].answer.headline} {by_id[e.run_id].answer.detail} |"
        for e in demo.entries
        if e.group == REPLAY
    ]
    return "\n".join(
        [
            "# Example runs",
            "",
            "Written by `scripts/render_docs.py` from the runs that `uv run qfin-agent demo` stores. Nothing here is",
            "typed by hand. Apple's figures are real. Larkfield is a fictional company with fictional prices.",
            "",
            *block("Apple, the quarter", runs[(APPLE, "Quarter")]),
            *block("Apple, nine months", runs[(APPLE, "Nine months")]),
            "## Larkfield (fictional), as its report and correction arrive",
            "",
            *replay,
            "",
            *block("Larkfield (fictional), raise a 5% holding to 20%", base),
            *block("The same run under a 25% cap", child),
        ]
    )


def screenshots(page_path: Path) -> None:
    from playwright.sync_api import Error, sync_playwright

    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch()
        except Error:
            found = sorted((Path.home() / ".cache/ms-playwright").glob("chromium-*/chrome-linux*/chrome"))
            browser = playwright.chromium.launch(executable_path=found[-1])
        for scheme in ("light", "dark"):
            page = browser.new_page(viewport={"width": 1200, "height": 1010}, color_scheme=scheme)
            page.goto(page_path.as_uri())
            page.screenshot(path=DOCS / "images" / f"apple-{scheme}.png")
        browser.close()


def main() -> int:
    configure_logging(logging.ERROR)
    with tempfile.TemporaryDirectory() as folder:
        demo = Demo(Path(folder))
        demo.run()
        text, target = example(demo), DOCS / "example.md"
        if "--check" in sys.argv:
            current = target.read_text("utf-8") == text
            print("docs/example.md is current" if current else "docs/example.md is out of date: rerun this script")
            return 0 if current else 1
        target.write_text(text, "utf-8")
        screenshots((Path(folder) / "index.html").resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
