"""Draw blind statement review sheets from a CSV of candidate filing coordinates."""

import argparse
import csv
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

FIELDS = ("accession", "statement_name", "line_label", "period")


def sample(source: Path, count: int) -> list[tuple[str, ...]]:
    """Round robin by issuer and metric. A shared input is reviewed only once."""
    groups: dict[tuple[str, str], deque[tuple[str, ...]]] = defaultdict(deque)
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            group = row["issuer"], row["metric"]
            coordinates = tuple(row[key] for key in FIELDS)
            if not all(field and field.strip() for field in (*group, *coordinates)):
                raise ValueError("Incomplete filing coordinate")
            groups[group].append(coordinates)

    # Iterating sorted (issuer, metric) pairs directly can fill the sheet before
    # even reaching the last issuer. Rotate through issuers first, then prefer
    # the least represented available measure, breaking ties alphabetically.
    issuers = sorted({issuer for issuer, _ in groups})
    queues = {key: deque(sorted(items)) for key, items in groups.items()}
    counts: Counter[str] = Counter()
    selected: list[tuple[str, ...]] = []
    while len(selected) < count:
        before = len(selected)
        for issuer in issuers:
            choices = sorted((counts[m], m) for (i, m), q in queues.items() if issuer == i and q)
            for _, metric in choices:
                queue = queues[issuer, metric]
                while queue and queue[0] in selected:
                    queue.popleft()
                if queue:
                    selected.append(queue.popleft())
                    counts[metric] += 1
                    break
            if len(selected) == count:
                break
        if before == len(selected):
            raise ValueError(f"Need {count} distinct cells, found {before}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("--repeat", action="store_true", help="Output only the 12 blind repeat readings")
    args = parser.parse_args()
    cells = sample(args.candidates, 48)
    writer = csv.writer(sys.stdout)
    writer.writerow((*FIELDS, "value"))
    for cell in cells[3::4] if args.repeat else cells:
        writer.writerow((*cell, ""))


if __name__ == "__main__":
    main()
