"""Versioned tag priority, research vocabulary and metric definitions."""

import json
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from pydantic import Field, ValidationError

from qfin_agent.evidence.bundle import BUNDLE
from qfin_agent.financials.contracts import Record, Unit
from qfin_agent.runs import digest

ROOT = BUNDLE / "registry"
METRIC_VERSION = "metrics-1"


class RegistryError(ValueError):
    pass


class ConceptSpec(Record):
    id: str = Field(pattern="^[a-z][a-z0-9_]*$")
    kind: Literal["flow", "instant"]
    unit: Literal["USD"] = "USD"
    optional: bool = False
    tags: list[str] = Field(min_length=1)
    derive: str | None = None
    note: str = ""


class ConceptMap(Record):
    version: str
    sha256: str
    concepts: dict[str, ConceptSpec]

    def tags(self) -> frozenset[str]:
        return frozenset(tag for spec in self.concepts.values() for tag in spec.tags)


def load_concepts(local: Path | None = None) -> ConceptMap:
    """A local entry for an existing ID can only append tags."""
    entry: object = "concepts"
    specs: dict[str, ConceptSpec] = {}
    try:
        base = json.loads((ROOT / "concepts.json").read_text("utf-8"))
        additions = json.loads(local.read_text("utf-8"))["concepts"] if local and local.exists() else []
        for extension, rows in ((False, base["concepts"]), (True, additions)):
            seen: set[str] = set()
            if not isinstance(rows, list):
                raise RegistryError("concepts must be a list")
            for entry in rows:
                key = entry["id"]
                if key in seen:
                    raise RegistryError(f"Duplicate concept {key}")
                seen.add(key)
                if extension and key in specs:
                    if set(entry) != {"id", "tags"} or not entry["tags"]:
                        raise RegistryError(f"Only additional tags allowed for {key}")
                    entry = specs[key].model_dump() | {"tags": specs[key].tags + entry["tags"]}
                specs[key] = ConceptSpec.model_validate(entry)
        used: dict[str, str] = {}
        for key, spec in specs.items():
            for tag in spec.tags:
                if not tag.strip() or tag in used:
                    raise RegistryError(f"Empty or duplicate tag {tag!r} for {key} and {used.get(tag)}")
                used[tag] = key
        return ConceptMap(version=base["version"], sha256=digest([base["version"], specs]), concepts=specs)
    except (KeyError, TypeError, ValidationError, json.JSONDecodeError, OSError) as exc:
        raise RegistryError(f"Invalid registry entry {entry}") from exc


class Refusal(Record):
    reason: str
    measurable: list[str]


class Glossary(Record):
    metrics: dict[str, list[str]]
    themes: dict[str, list[str]]
    lines: dict[str, list[str]]
    unsupported: dict[str, Refusal]


def load_glossary() -> Glossary:
    try:
        result = Glossary.model_validate_json((ROOT / "glossary.json").read_bytes())
    except ValidationError as exc:
        raise RegistryError(f"Invalid glossary entry {exc.errors()[0]['loc']}") from exc
    if result.metrics.keys() != METRICS.keys():
        raise RegistryError("Glossary does not cover the metric registry.")
    return result


class MetricSpec(Record):
    metric_id: str
    version: int = 1
    label: str
    formula: str
    inputs: list[str]
    unit: Unit
    better: Literal["higher", "lower", "neutral"]
    templates: list[str] = Field(default_factory=lambda: ["general"])
    caution: str
    limitations: list[str]


def _spec(
    key: str,
    formula: str,
    inputs: str,
    caution: str,
    unit: Unit = "fraction",
    *,
    neutral: bool = False,
    label: str = "",
) -> MetricSpec:
    return MetricSpec(
        metric_id=key,
        label=label or key.replace("_", " ").capitalize(),
        formula=formula,
        inputs=inputs.split(),
        unit=unit,
        better="neutral" if neutral else "higher",
        caution=caution,
        limitations=[caution, "Consolidated USD statements only."],
    )


_FCF = "Cash paid for property and equipment excludes assets acquired under finance leases."
METRICS: Mapping[str, MetricSpec] = MappingProxyType(
    {
        s.metric_id: s
        for s in (
            _spec("revenue", "Sum of total revenue", "revenue", "Includes acquisitions and extra weeks.", "USD"),
            _spec(
                "gross_margin",
                "(Revenue - cost of revenue) ÷ revenue",
                "revenue cost_of_revenue",
                "Cost classifications differ. Total revenue can include membership fees.",
            ),
            _spec(
                "operating_margin", "Operating income ÷ revenue", "operating_income revenue", "Includes one-off items."
            ),
            _spec(
                "net_margin", "Net income ÷ revenue", "net_income revenue", "Includes tax effects and investment gains."
            ),
            _spec(
                "operating_cash_flow",
                "Sum of operating cash flows",
                "operating_cash_flow",
                "Affected by working capital timing.",
                "USD",
            ),
            _spec(
                "capital_expenditure",
                "Sum of cash capital expenditures",
                "capital_expenditure",
                _FCF,
                "USD",
                neutral=True,
            ),
            _spec(
                "free_cash_flow",
                "Operating cash flow less capital expenditure",
                "operating_cash_flow capital_expenditure",
                "Non-GAAP measure. " + _FCF,
                "USD",
            ),
            _spec(
                "free_cash_flow_margin",
                "(Operating cash flow - capital expenditure) ÷ revenue",
                "operating_cash_flow capital_expenditure revenue",
                "Non-GAAP measure. " + _FCF,
            ),
            _spec(
                "capex_intensity", "Capital expenditure ÷ revenue", "capital_expenditure revenue", _FCF, neutral=True
            ),
            _spec(
                "cash_conversion",
                "Operating cash flow ÷ net income",
                "operating_cash_flow net_income",
                "Non-operating gains can distort this measure. Requires positive net income.",
                "times",
                neutral=True,
            ),
            _spec(
                "rnd_intensity",
                "Research and development ÷ revenue",
                "research_development revenue",
                "Excludes capitalized development.",
                neutral=True,
                label="R&D intensity",
            ),
            _spec(
                "current_ratio",
                "Current assets ÷ current liabilities",
                "current_assets current_liabilities",
                "Fast-moving retailers can operate with low ratios.",
                "times",
                neutral=True,
            ),
            _spec(
                "inventory_turnover",
                "Cost of revenue ÷ average inventory",
                "cost_of_revenue inventory revenue",
                "Compare within an industry. Five balances or two for all. Requires inventory of at least 1% of sales.",
                "times",
            ),
            _spec(
                "operating_working_capital",
                "(Receivables + inventory - payables) ÷ revenue",
                "receivables inventory payables revenue",
                "Seasonal balances at the reporting date.",
                neutral=True,
            ),
        )
    }
)
