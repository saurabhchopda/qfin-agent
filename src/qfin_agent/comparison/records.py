"""Immutable comparison artifacts with non-deterministic metadata kept separately."""

import re
from pathlib import Path
from typing import Literal

from qfin_agent.comparison.contracts import ComparisonRecord, ComparisonSidecar
from qfin_agent.runs import WriteOnceStore

Reproduction = Literal[
    "identical",
    "different code or registry version, playback only",
    "model run, playback only",
    "evidence missing in this workspace",
    "mismatch",
]


class ComparisonStore(WriteOnceStore[ComparisonRecord]):
    def __init__(self, root: Path):
        super().__init__(root, ComparisonRecord, "cmp-", "timing.json")

    def _folder(self, run_id: str) -> Path:
        if not re.fullmatch(r"cmp-[a-f0-9]{16}", run_id):
            raise KeyError(run_id)
        return self._root / run_id

    def save(self, record: ComparisonRecord, timing: ComparisonSidecar) -> Path:
        return self._save(record.comparison_id, record, timing)

    def timing(self, key: str) -> ComparisonSidecar:
        path = self._folder(key) / self._sidecar
        if not path.exists():
            raise KeyError(key)
        return ComparisonSidecar.model_validate_json(path.read_bytes())
