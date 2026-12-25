"""Ridge regression for next-five-session realized volatility, stored as plain JSON."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator

from qfin_agent.forecast.features import FEATURES, FLOOR, HORIZON, Array, annualized_pct
from qfin_agent.runs import digest


class FitConfig(BaseModel):
    """Chosen on the validation period only. `window` is the number of training rows, or None for all."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha: float
    window: int | None = None
    features: tuple[str, ...] = FEATURES


class RidgeModel(BaseModel):
    """Predicts log(future volatility / EWMA volatility). Coefficients apply to standardized features."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    config: FitConfig
    mean: list[float]
    scale: list[float]
    coefficients: list[float]
    intercept: float
    rows: int

    @model_validator(mode="after")
    def _aligned(self) -> RidgeModel:
        if not len(self.config.features) == len(self.mean) == len(self.scale) == len(self.coefficients):
            raise ValueError("model arrays do not match the feature list")
        if not np.isfinite([*self.mean, *self.scale, *self.coefficients, self.intercept]).all():
            raise ValueError("model has a non-finite value")
        return self

    def variance(self, features: Array, base: Array) -> Array:
        """Forecast mean daily variance over the next five sessions."""
        chosen = features[:, _columns(self.config)]
        standard = (chosen - np.array(self.mean)) / np.array(self.scale)
        return base * np.exp(2 * (standard @ np.array(self.coefficients) + self.intercept))


def _columns(config: FitConfig) -> list[int]:
    return [FEATURES.index(name) for name in config.features]


def fit(features: Array, base: Array, future: Array, config: FitConfig) -> RidgeModel:
    """Fit on rows whose five-session outcome is already known. The scaler sees only these rows."""
    if config.window:
        features, base, future = features[-config.window :], base[-config.window :], future[-config.window :]
    if np.isnan(future).any():
        raise ValueError("training rows include an outcome that had not matured")
    x = features[:, _columns(config)]
    y = np.log(np.maximum(future, FLOOR) / base) / 2
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    z = (x - mean) / scale
    gram = z.T @ z + config.alpha * len(y) * np.eye(z.shape[1])
    coefficients = np.linalg.solve(gram, z.T @ (y - y.mean()))

    # Ten significant digits hide last-bit differences between CPU math libraries.
    def tidy(values: Array) -> list[float]:
        return [float(f"{v:.10g}") for v in values]

    return RidgeModel(
        config=config,
        mean=tidy(mean),
        scale=tidy(scale),
        coefficients=tidy(coefficients),
        intercept=tidy(np.array([y.mean()]))[0],
        rows=len(y),
    )


class TrainingData(BaseModel):
    """Which prices a model saw. The prices themselves are not redistributed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    series: str
    source_url: str
    source_sha256: str
    member: str
    member_sha256: str
    first_session: date
    last_session: date
    last_label_origin: date


class ModelArtifact(BaseModel):
    """A fitted model with everything needed to check or rebuild it. The version is a hash of the fit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    created_at: datetime
    code: str
    horizon_sessions: int = HORIZON
    data: TrainingData
    model: RidgeModel

    @staticmethod
    def version_of(data: TrainingData, model: RidgeModel) -> str:
        return f"ridge-{data.last_session:%Y%m%d}-{digest([data, model])[:8]}"

    @model_validator(mode="after")
    def _version_matches_content(self) -> ModelArtifact:
        if self.version != self.version_of(self.data, self.model):
            raise ValueError(f"model {self.version} does not match its content")
        return self

    def predict_pct(self, features: Array, base: Array) -> Array:
        return annualized_pct(self.model.variance(features, base))


def load_artifact(path: Path) -> ModelArtifact:
    """Parse JSON only. Nothing in a model file can execute."""
    return ModelArtifact.model_validate_json(path.read_text("utf-8"))
