"""Match stable company IDs before interpreting subject words."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from qfin_agent.financials.contracts import Entity
from qfin_agent.financials.registry import ROOT


@dataclass(frozen=True)
class Resolution:
    spans: list[tuple[int, int]]
    matches: list[str]
    ambiguities: list[str]
    unknown_companies: list[str]

    def remove(self, text: str) -> str:
        # Leave offsets intact for subsequent phrase matching.
        for lo, hi in self.spans:
            text = text[:lo] + " " * (hi - lo) + text[hi:]
        return text


@lru_cache(maxsize=1)
def _aliases() -> dict[str, list[str]]:
    return json.loads((ROOT / "aliases.json").read_text("utf-8"))


def display_name(key: str) -> str:
    names = _aliases().get(key)
    return f"{names[0]} ({key})" if names else key


def identifiers(entity: Entity) -> set[str]:
    return {entity.issuer_id, *entity.tickers, str(entity.cik), str(entity.cik).zfill(10)}


def resolve(text: str, entities: Sequence[Entity]) -> Resolution:
    candidates: dict[tuple[int, int], set[str]] = {}
    for company in entities:
        ids = identifiers(company)
        names = {company.name, *company.aliases, *_aliases().get(company.issuer_id, [])}
        for name in sorted(ids | names):
            if not name.strip():
                continue
            strict = name in ids or (
                name.isupper() and len(name) <= 5 and name not in _aliases().get(company.issuer_id, [])
            )
            if name.isdecimal() and len(name) < 4:
                continue
            pattern = r"(?<!\w)" + re.escape(name) + r"(?!\w|[- ]analysis\b)"
            for match in re.finditer(pattern, text, 0 if strict else re.I):
                candidates.setdefault(match.span(), set()).add(company.issuer_id)
    spans: list[tuple[int, int]] = []
    matches: list[str] = []
    ambiguous = []
    for lo, hi in sorted(candidates, key=lambda pair: (pair[0] - pair[1], pair[0])):
        if any(lo < b and hi > a for a, b in spans):
            continue
        spans.append((lo, hi))
        found = candidates[lo, hi]
        if len(found) == 1:
            matches.extend(found)
        else:
            ambiguous.append(text[lo:hi])
    result = Resolution(sorted(spans), sorted(set(matches)), ambiguous, [])
    other = result.remove(text)
    for word in re.findall(r"\b[A-Z]{2,6}\b", other):
        if word not in {"FCF", "RND", "TTM", "YOY", "YTD", "USD", "AI", "EPS", "FY", "VS", "AND", "OR"}:
            result.unknown_companies.append(word)
    return result
