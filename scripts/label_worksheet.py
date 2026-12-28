"""Recompute author-specified worksheet rows from local SEC companyfacts, with no selection rules."""

import argparse
import ast
import gzip
import json
import operator
import re
from decimal import Decimal, localcontext
from functools import cache
from pathlib import Path

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


@cache
def facts(path: Path) -> dict:
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as source:
        return json.load(source, parse_float=Decimal)["facts"]["us-gaap"]


def lookup(path: Path, accession: str, tag: str, start: str, end: str) -> Decimal:
    matches = {
        Decimal(row["val"])
        for row in facts(path)[tag]["units"]["USD"]
        if (row["accn"], row.get("start", ""), row["end"]) == (accession, start, end)
    }
    if len(matches) != 1:
        raise ValueError(f"{accession} {tag} {start} {end}: missing or conflicting USD values")
    return matches.pop()


def calculate(expression: str, values: dict[str, Decimal]) -> Decimal:
    """Only integer constants, earlier references and the four elementary operations."""

    def read(node: ast.AST) -> Decimal:
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Decimal(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](read(node.left), read(node.right))
        raise ValueError(expression)

    with localcontext() as context:
        context.prec = 40
        return read(ast.parse(expression, mode="eval").body)


def worksheet(raw: Path, path: Path) -> dict[str, Decimal]:
    """Read pipe tables. A blank result permits a new calculation before recording the answer."""
    values: dict[str, Decimal] = {}
    for line in path.read_text().splitlines():
        if not line.startswith("| "):
            continue
        kind, name, *args, result = (s.strip() for s in line.strip("|").split("|"))
        if kind in ("Type", "---"):
            continue
        if not name.isidentifier() or name in values:
            raise ValueError(f"{path}: invalid or repeated reference {name}")
        if kind == "USD":
            ticker, accession, tag, start, end = args
            if not re.fullmatch("[A-Z]+", ticker):
                raise ValueError(ticker)
            source = raw / f"cf_{ticker}.json"
            values[name] = lookup(
                source if source.exists() else source.with_suffix(".json.gz"), accession, tag, start, end
            )
        elif kind == "calc":
            (expression,) = args
            values[name] = calculate(expression, values)
        else:
            raise ValueError(line)
        if result and Decimal(result) != values[name]:
            raise ValueError(f"{path}: {name} expected {result}, computed {values[name]}")
    if not values and "No numerical operands." not in path.read_text():
        raise ValueError(f"{path}: no rows")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Directory of cf_SYMBOL.json or cf_SYMBOL.json.gz")
    parser.add_argument("sheets", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.sheets:
        print(json.dumps({"sheet": path.name, "rows": worksheet(args.raw, path)}, default=str))


if __name__ == "__main__":
    main()
