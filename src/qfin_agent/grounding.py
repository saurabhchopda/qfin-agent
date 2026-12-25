"""Checks that a claim is backed by the passage it cites.

A resolving citation is not support. A claim survives only if its quotation appears word for word
in the cited passage and every number in the claim appears in that quotation. This does not prove
entailment: a claim can still misread a genuine quotation.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from qfin_agent.models.schemas import Claim

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def normalize(text: str) -> str:
    """Collapse whitespace and unify typographic quotes and dashes."""
    table = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})
    return " ".join(text.translate(table).split())


def numbers(text: str) -> set[str]:
    return {m.group().replace(",", "").rstrip(".") for m in _NUMBER.finditer(text)}


def is_supported(claim: Claim, passages: Mapping[str, str]) -> bool:
    passage = passages.get(claim.passage_id)
    if passage is None or normalize(claim.quote) not in normalize(passage):
        return False
    return numbers(claim.text) <= numbers(claim.quote)


def split_supported(claims: Sequence[Claim], passages: Mapping[str, str]) -> tuple[list[Claim], list[Claim]]:
    """Return (supported, rejected) claims."""
    supported = [c for c in claims if is_supported(c, passages)]
    return supported, [c for c in claims if c not in supported]
