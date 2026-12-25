"""Data access, walk-forward evaluation and reproducible training for the volatility model."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import urllib.request
import zipfile
from collections.abc import Callable
from datetime import UTC, date, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np

from qfin_agent import __version__
from qfin_agent.forecast.features import (
    HORIZON,
    WINDOW,
    Array,
    annualized_pct,
    feature_rows,
    realized_variance,
    trailing_five_variance,
)
from qfin_agent.forecast.model import FitConfig, ModelArtifact, RidgeModel, TrainingData, fit

# Daily index prices shipped inside the open-source `arch` package. Downloaded from PyPI, never redistributed here.
SOURCE_URL = (
    "https://files.pythonhosted.org/packages/09/05/14d9b2773fea75d87e9e55a85f531ed615538eddf18a4b3cad4e34e2f12d/"
    "arch-7.2.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
)
SOURCE_SHA256 = "5c8939ebc83dea0cf22423669b4f523cc47a7f3f5d7af9d7af179aaf21c566f3"
MEMBERS = {
    "sp500": ("arch/data/sp500/sp500.csv.gz", "1e028cbb9c400cc018c816ccc439b33c919387e726c3ed5ca2c05c82746059de"),
    "nasdaq": ("arch/data/nasdaq/nasdaq.csv.gz", "b2009535343ebb14e0aa11ed086788d2997a416ffe4f9450eed9a561ae30ac59"),
}
REFIT_EVERY = 63


class Series:
    """One price series turned into model rows. Row i is a forecast made at the close of `days[i]`."""

    def __init__(self, name: str, sessions: list[date], prices: Array):
        self.name, self.sessions, self.prices = name, sessions, prices
        self.features, self.base = feature_rows(prices)
        self.future = realized_variance(prices)
        self.persistence = trailing_five_variance(prices)
        self.days = np.array(sessions[WINDOW - 1 :], dtype="datetime64[D]")

    def rows(self, first: str, last: str) -> Array:
        """Row numbers dated within [first, last] whose outcome also ends by `last`."""
        inside = (self.days >= np.datetime64(first)) & (self.days <= np.datetime64(last))
        inside[:-HORIZON] &= self.days[HORIZON:] <= np.datetime64(last)
        return np.flatnonzero(inside & ~np.isnan(self.future))


def fetch(folder: Path) -> Path:
    """Download the pinned package file once and verify its hash."""
    target = folder / "arch-7.2.0.whl"
    if not target.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCE_URL, timeout=60) as response:
            target.write_bytes(response.read())
    if hashlib.sha256(target.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"{target} does not match its pinned hash")
    return target


def load_series(package: Path, name: str) -> Series:
    """Read one CSV out of the package file as data. No code from the package runs."""
    member, expected = MEMBERS[name]
    with zipfile.ZipFile(package) as archive:
        blob = archive.read(member)
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"{member} does not match its pinned hash")
    rows = list(csv.DictReader(io.StringIO(gzip.decompress(blob).decode())))
    sessions = [datetime.strptime(r["Date"], "%m/%d/%Y").date() for r in rows]  # noqa: DTZ007
    prices = np.array([[float(r[k]) for k in ("High", "Low", "Close")] for r in rows])
    if any(b <= a for a, b in pairwise(sessions)) or not (prices > 0).all():
        raise ValueError(f"{name} has unordered sessions or non-positive prices")
    return Series(name, sessions, prices)


def matured(row: int) -> slice:
    """Training rows whose five-session outcome is known at the close of `row`."""
    return slice(0, max(0, row - HORIZON + 1))


def walk_forward(series: Series, rows: Array, config: FitConfig, *, every: int = REFIT_EVERY) -> dict[str, Array]:
    """Forecast each row with a model refitted every `every` rows from matured outcomes only."""
    ridge, scaled = np.empty(len(rows)), np.empty(len(rows))
    for start in range(0, len(rows), every):
        block = rows[start : start + every]
        past = matured(int(block[0]))
        history = series.features[past], series.base[past], series.future[past]
        model = fit(*history, config)
        constant = fit(*history, config.model_copy(update={"alpha": 1e12}))  # Shrinks every slope to zero.
        ridge[start : start + every] = model.variance(series.features[block], series.base[block])
        scaled[start : start + every] = constant.variance(series.features[block], series.base[block])
    daily = {
        "ridge": ridge,
        "persistence": series.persistence[rows],
        "ewma": series.base[rows],
        "ewma_scaled": scaled,
        "realized": series.future[rows],
    }
    return {name: annualized_pct(values) for name, values in daily.items()}


def block_bootstrap(
    differences: Array, *, block: int = 21, draws: int = 5000, seed: int = 20181231
) -> tuple[float, float]:
    """95% interval for a mean of dependent values, from circular blocks of consecutive sessions."""
    n = len(differences)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, -(-n // block)))
    index = (starts[:, :, None] + np.arange(block)) % n
    means = differences[index.reshape(draws, -1)[:, :n]].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def train(
    series: Series, last_session: date, config: FitConfig, clock: Callable[[], datetime] = lambda: datetime.now(UTC)
) -> ModelArtifact:
    """Fit on everything known at the close of `last_session`."""
    end = int(np.searchsorted(series.days, np.datetime64(last_session), side="right")) - 1
    past = matured(end)
    model: RidgeModel = fit(series.features[past], series.base[past], series.future[past], config)
    member, member_sha = MEMBERS.get(series.name, ("", ""))
    first = past.stop - model.rows
    data = TrainingData(
        series=series.name,
        source_url=SOURCE_URL if member else "synthetic",
        source_sha256=SOURCE_SHA256 if member else "",
        member=member,
        member_sha256=member_sha,
        first_session=series.sessions[first],
        last_session=series.days[end].item(),
        last_label_origin=series.days[past.stop - 1].item(),
    )
    return ModelArtifact(
        version=ModelArtifact.version_of(data, model),
        created_at=clock().replace(microsecond=0),
        code=__version__,
        data=data,
        model=model,
    )


def rebuild(artifact: ModelArtifact, series: Series) -> ModelArtifact:
    """Refit from the manifest inside an artifact. The version matches only if every number does."""
    return train(series, artifact.data.last_session, artifact.model.config)
