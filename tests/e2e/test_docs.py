"""Documentation claims are compared with the artifacts they come from."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "evals").rglob("*.md"))]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_to_files_resolve(page: Path) -> None:
    text = page.read_text("utf-8")
    targets = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|srcset)="([^"]+)"', text)
    local = [t.split("#")[0] for t in targets if not t.startswith(("https://", "http://", "#"))]
    assert [t for t in local if not (page.parent / t).exists()] == []


def test_readme_numbers_match_the_published_results() -> None:
    readme = " ".join((ROOT / "README.md").read_text("utf-8").split())
    summary = json.loads((ROOT / "evals/results/summary.json").read_text())
    supported = {
        s["method"]: int(s["fully_supported"].split("/")[0])
        for s in summary["systems"]
        if s["answerer"] == "graph" and not s["period_filter"]
    }
    lexical, dense, hybrid = (supported[m] for m in ("lexical", "dense", "hybrid"))
    assert f"BM25 {lexical}, embeddings {dense}, hybrid {hybrid} fully supported" in readme
    assert f"search gave {lexical} fully supported answers. Adding embeddings gave {hybrid}." in readme
    primary = summary["comparisons"]["primary_hybrid_vs_lexical"]
    assert f"p = {primary['p_value']:.2f}" in readme
    assert f"fully supported {lexical / primary['pairs']:.0%} of" in readme

    errors = json.loads((ROOT / "evals/volatility/final.json").read_text())["results"][0]
    best = min(v for k, v in errors["mae"].items() if k != "ridge")
    assert f"Error of {errors['mae']['ridge']:.2f} points against {best:.2f} for the best baseline" in readme
    worst = errors["largest_ridge_misses"][0]
    assert f"it said {worst['ridge']}% and {worst['realized']}% followed" in readme

    modes = json.loads((ROOT / "docs/performance.json").read_text())["results"]
    alone = {m["mode"]: m["ms"]["p50"] for m in modes if m["concurrency"] == 1}
    full = alone["answer, forecast and policy"]
    assert f"Median {alone['answer']:.1f} ms for a margin answer, {full:.1f} ms with forecast and policy" in readme
    assert not any(m["failures"] for m in modes)
