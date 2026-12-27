from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pytest

from qfin_agent.comparison.alignment import align
from qfin_agent.comparison.contracts import Window

DAY = date(2025, 10, 1)
NOW = datetime(2025, 12, 31, tzinfo=UTC)


class History:
    def __init__(self, *offsets):
        self.ends = [DAY + timedelta(days=d) for d in offsets]

    def quarter_ends(self):
        return self.ends

    def window(self, concept, end, n):
        return [
            SimpleNamespace(end=end - timedelta(weeks=i * 13), start=end - timedelta(weeks=i * 13, days=90))
            for i in range(n)
        ]


@pytest.mark.parametrize(("skew", "accepted"), [(45, True), (46, False)])
def test_alignment_boundary(skew, accepted):
    result = align({"A": History(0), "B": History(skew), "C": History(-220)}, NOW, Window())
    assert ("B" in result.windows) == accepted
    assert result.failures[0].code == "STALE"
    assert result.windows["A"].weeks == [13] * 8


def test_earlier_tie_and_pairwise_skew():
    result = align({"A": History(0), "B": History(-42, 42), "C": History(43)}, NOW, Window())
    assert result.windows["B"].quarter_ends[-1] == DAY - timedelta(days=42)
    assert result.windows["B"].newer_quarter_excluded == DAY + timedelta(days=42)
    assert result.failures[0].issuer_id == "C"
