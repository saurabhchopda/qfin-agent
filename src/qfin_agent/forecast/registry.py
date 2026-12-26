"""Model registry: write-once artifacts plus an append-only activation log.

A rollback is a new activation of an older version, so an earlier as-of time still resolves to the
model that was active then.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from qfin_agent.evidence.models import UtcDatetime
from qfin_agent.forecast.model import ModelArtifact, load_artifact


class Activation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    available_at: UtcDatetime
    basis: Literal["observed", "fictional"] = Field(description="Whether the time is real or part of a scenario.")
    reason: str


class _Log(BaseModel):
    model_config = ConfigDict(extra="forbid")

    activations: list[Activation] = []


class ModelRegistry:
    def __init__(self, folder: Path):
        self._folder = folder

    def add(self, artifact: ModelArtifact) -> None:
        path = self._path(artifact.version)
        if path.exists():
            if load_artifact(path) != artifact:
                raise ValueError(f"{artifact.version} already exists with different content")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(artifact.model_dump_json(indent=2) + "\n", "utf-8")

    def activate(self, activation: Activation) -> None:
        """Append one activation. Earlier entries are never edited."""
        self.get(activation.version)
        log = self.activations()
        if log and activation.available_at < log[-1].available_at:
            raise ValueError("an activation cannot be dated before the latest one")
        body = _Log(activations=[*log, activation]).model_dump_json(indent=2)
        (self._folder / "activations.json").write_text(body + "\n", "utf-8")

    def activations(self) -> list[Activation]:
        path = self._folder / "activations.json"
        return _Log.model_validate_json(path.read_text("utf-8")).activations if path.exists() else []

    def get(self, version: str) -> ModelArtifact:
        path = self._path(version)
        if not path.exists():
            raise KeyError(version)
        return load_artifact(path)

    def versions(self) -> list[str]:
        return sorted(p.stem for p in self._folder.glob("ridge-*.json"))

    def active(self, as_of: datetime) -> tuple[ModelArtifact, Activation] | None:
        """Return the model in service at `as_of`, or None if none was available yet."""
        eligible = [a for a in self.activations() if a.available_at <= as_of]
        return (self.get(eligible[-1].version), eligible[-1]) if eligible else None

    def _path(self, version: str) -> Path:
        if not version.replace("-", "").isalnum():
            raise KeyError(version)
        return self._folder / f"{version}.json"
