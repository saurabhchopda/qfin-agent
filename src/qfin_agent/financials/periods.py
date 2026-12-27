"""Map observations per accession and derive periods using only eligible vintages."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, localcontext

from qfin_agent.financials.contracts import FactRow, Gap
from qfin_agent.financials.edgar import PERIODIC
from qfin_agent.financials.registry import ConceptMap

DAY = timedelta(days=1)
QUARTER = range(77, 121)
YEAR = range(350, 381)

Period = tuple[str, date | None, date]


def observations(rows: Sequence[FactRow], concepts: ConceptMap) -> dict[Period, dict[str, list[FactRow]]]:
    """Keep all values of the selected tag, so a conflict cannot be hidden by a fallback."""
    groups: dict[Period, dict[str, list[FactRow]]] = defaultdict(dict)
    tags = {tag: (key, i) for key, spec in concepts.concepts.items() for i, tag in enumerate(spec.tags)}
    for row in rows:
        if row.unit != "USD" or row.tag not in tags or row.form not in PERIODIC:
            continue
        key, priority = tags[row.tag]
        group = groups[row.accession, row.start, row.end]
        items = group.get(key, [])
        if not items or priority < tags[items[0].tag][1]:
            group[key] = [row]
        elif row.tag == items[0].tag and all(old.value != row.value for old in items):
            items.append(row)
    return groups


@dataclass(frozen=True)
class Vintage:
    row: FactRow
    conflict: bool = False


@dataclass(frozen=True)
class Vintages:
    concept: str
    spans: dict[tuple[date | None, date], list[Vintage]] = field(default_factory=dict)


@dataclass(frozen=True)
class Subtraction:
    long: FactRow
    short: FactRow

    @property
    def value(self) -> Decimal:
        with localcontext(prec=40):
            return self.long.value - self.short.value


@dataclass(frozen=True)
class Quarter:
    start: date
    end: date
    value: Decimal
    facts: tuple[FactRow, ...]
    subtraction: Subtraction | None = None

    @property
    def weeks(self) -> int:
        return ((self.end - self.start).days + 4) // 7

    @property
    def derived(self) -> bool:
        return self.subtraction is not None


@dataclass(frozen=True)
class Instant:
    end: date
    value: Decimal
    row: FactRow

    @property
    def facts(self) -> tuple[FactRow]:
        return (self.row,)


@dataclass(frozen=True)
class Trailing:
    start: date
    end: date
    value: Decimal
    quarters: tuple[Quarter, ...]
    facts: tuple[FactRow, ...]

    @property
    def weeks(self) -> int:
        return ((self.end - self.start).days + 4) // 7

    @property
    def flags(self) -> list[str]:
        return ([] if self.quarters else ["single_route"]) + (["EXTRA_WEEK"] if self.weeks == 53 else [])


def vintages(rows: Sequence[FactRow], concepts: ConceptMap) -> dict[str, Vintages]:
    result = {key: Vintages(key) for key in concepts.concepts}
    for (_, start, end), group in observations(rows, concepts).items():
        for key, items in group.items():
            result[key].spans.setdefault((start, end), []).append(Vintage(items[0], len(items) > 1))
    for series in result.values():
        for versions in series.spans.values():
            versions.sort(key=lambda v: (v.row.available_at, v.row.accession))
    return result


def matched(long: Sequence[Vintage], short: Sequence[Vintage]) -> Subtraction | None:
    """Do not subtract a later recast comparative from an earlier total, or vice versa."""
    for i in reversed(range(len(long))):
        total = long[i].row
        part = next((s for s in reversed(short) if s.row.available_at <= total.available_at), None)
        if not part:
            continue
        if part.conflict or long[i].conflict:
            return None
        if i and total.value != long[i - 1].row.value and part.row.available_at <= long[i - 1].row.available_at:
            continue
        return Subtraction(total, part.row)
    return None


def conflict(concept: str, end: date) -> Gap:
    return Gap(code="CONFLICT", concept=concept, period_end=end, detail="The filing has conflicting values.")


def derived(v: Vintages) -> dict[date, Quarter | Gap]:
    """Include independent candidates even where a direct observation wins."""
    by_start: dict[date, list[date]] = defaultdict(list)
    result: dict[date, Quarter | Gap] = {}
    for start, end in v.spans:
        if start is not None:
            by_start[start].append(end)
    for start, ends in by_start.items():
        for end in ends:
            for earlier in ends:
                if (end - earlier).days not in QUARTER or (earlier - start).days + 1 < QUARTER.start:
                    continue
                long, short = v.spans[start, end], v.spans[start, earlier]
                pair = matched(long, short)
                if pair:
                    result[end] = Quarter(earlier + DAY, end, pair.value, (pair.long, pair.short), pair)
                elif any(item.conflict for item in long + short):
                    result[end] = conflict(v.concept, end)
                else:
                    result[end] = Gap(
                        code="NO_COMMON_VINTAGE",
                        concept=v.concept,
                        period_end=end,
                        detail="No compatible filing vintages for the two cumulative amounts.",
                    )
    return result


def quarters(v: Vintages) -> dict[date, Quarter | Gap]:
    result = derived(v)
    for (start, end), items in v.spans.items():
        if start and (end - start).days + 1 in QUARTER:
            latest = items[-1]
            result[end] = (
                conflict(v.concept, end) if latest.conflict else Quarter(start, end, latest.row.value, (latest.row,))
            )
    return result


def roll_forward(v: Vintages, end: date) -> Trailing | None:
    """FY + current YTD - prior YTD. Match the residual FY leg on one accounting basis."""
    for (current_start, current_end), current in v.spans.items():
        if current_end != end or not current_start or current[-1].conflict:
            continue
        for (fy_start, fy_end), annual in v.spans.items():
            if not fy_start or fy_end + DAY != current_start or (fy_end - fy_start).days + 1 not in YEAR:
                continue
            for (prior_start, prior_end), prior in v.spans.items():
                if prior_start != fy_start or prior_end >= fy_end or (end - prior_end).days not in YEAR:
                    continue
                pair = matched(annual, prior)
                if pair:
                    now = current[-1].row
                    with localcontext(prec=40):
                        value = pair.long.value + now.value - pair.short.value
                    return Trailing(prior_end + DAY, end, value, (), (pair.long, now, pair.short))
    return None
