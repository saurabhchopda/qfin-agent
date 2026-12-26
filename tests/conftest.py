from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

from qfin_agent.evidence import EvidenceStore
from qfin_agent.evidence.bundle import load_bundle
from qfin_agent.runs import AnalysisRequest, RunRecord
from qfin_agent.service import AnalystService

Ask = Callable[..., RunRecord]


@pytest.fixture
def store() -> EvidenceStore:
    return load_bundle(EvidenceStore())


@pytest.fixture
def service(store: EvidenceStore) -> AnalystService:
    return AnalystService(store)


@pytest.fixture
def ask(service: AnalystService) -> Ask:
    def _ask(question: str, as_of: str, **fields: Any) -> RunRecord:
        request = AnalysisRequest(question=question, as_of=as_of, **fields)
        return asyncio.run(service.analyze(request))[0]

    return _ask
