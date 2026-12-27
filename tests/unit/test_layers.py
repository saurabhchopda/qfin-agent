import ast
import json
import re
from importlib.util import resolve_name
from pathlib import Path

import qfin_agent

ROOT = Path(qfin_agent.__file__).parent


def dependencies(path: Path, source: str) -> set[str]:
    package = ".".join(("qfin_agent", *path.parent.parts))
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(n.name for n in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = resolve_name("." * node.level + (node.module or ""), package)
            names.update(prefix + "." + n.name for n in node.names)
    return {name.removeprefix("qfin_agent.") for name in names if name.startswith("qfin_agent.")}


def forbidden(path: Path, source: str) -> set[str]:
    blocked = ["evals"]
    if path.parts[0] == "financials":
        blocked += ["comparison", "investigation", "service", "api"]
    if path.as_posix() == "comparison/verify.py":
        blocked += ["financials.metrics", "financials.periods", "financials.panel", "comparison.engine"]
    if path.parts[0] in {"evidence", "investigation", "service.py", "questions.py"}:
        blocked += ["financials", "comparison"]
    return {n for n in dependencies(path, source) if any(n == b or n.startswith(b + ".") for b in blocked)}


def test_layers():
    assert forbidden(Path("comparison/verify.py"), "from ..financials import metrics")
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT)
        if rel.parts[0] not in {"cli.py", "evals"}:
            assert not forbidden(rel, path.read_text()), rel


def test_no_issuer_branches():
    aliases = json.loads((ROOT / "bundled/registry/aliases.json").read_text())
    names = [*aliases, *(n for group in aliases.values() for n in group)]
    for folder in ("financials", "comparison"):
        for path in (ROOT / folder).rglob("*.py"):
            assert not [n for n in names if re.search(r"\b" + re.escape(n) + r"\b", path.read_text())], path
