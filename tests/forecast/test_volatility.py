"""Volatility model: arithmetic, leakage, parity, artifacts and service behavior.

Prices here are synthetic. They test mechanics and support no claim about accuracy.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from helpers import session_dates
from qfin_agent.cli import main
from qfin_agent.evidence.bundle import BUNDLE
from qfin_agent.forecast.estimator import VolatilityForecaster
from qfin_agent.forecast.features import (
    HORIZON,
    WINDOW,
    annualized_pct,
    feature_rows,
    price_arrays,
    realized_variance,
    trailing_five_variance,
)
from qfin_agent.forecast.model import FitConfig, ModelArtifact, fit
from qfin_agent.forecast.registry import Activation, ModelRegistry
from qfin_agent.forecast.training import Series, block_bootstrap, matured, rebuild, train, walk_forward
from qfin_agent.models.schemas import OHLCVBar

RESULTS = Path(__file__).resolve().parents[2] / "evals" / "volatility"
MODELS = Path(str(BUNDLE / "models"))
CONFIG = FitConfig(alpha=0.001, window=200)


def synthetic(count: int = 500, seed: int = 7, scale: float = 0.01) -> np.ndarray:
    """High, low, close with slowly changing volatility."""
    rng = np.random.default_rng(seed)
    level = scale * np.exp(0.5 * np.sin(np.arange(count) / 40))
    close = 100 * np.exp(np.cumsum(level * rng.standard_normal(count)))
    spread = np.exp(level * rng.uniform(0.3, 1.2, count))
    return np.column_stack([close * spread, close / spread, close])


def series(prices: np.ndarray) -> Series:
    return Series("synthetic", session_dates(len(prices), date(2020, 1, 1)), prices)


def bars(prices: np.ndarray, start: date = date(2024, 1, 1)) -> list[OHLCVBar]:
    days = session_dates(len(prices), start)
    return [
        OHLCVBar(timestamp=datetime(d.year, d.month, d.day, tzinfo=UTC), open=c, high=h, low=low, close=c, volume=1.0)
        for d, (h, low, c) in zip(days, prices, strict=True)
    ]


# --- target and baselines


def test_target_matches_the_written_formula() -> None:
    prices = synthetic(90)
    row = 10
    origin = row + WINDOW - 1
    returns = [math.log(prices[origin + k, 2] / prices[origin + k - 1, 2]) for k in range(1, HORIZON + 1)]
    expected = 100 * math.sqrt(252 / 5 * sum(r * r for r in returns))
    assert annualized_pct(realized_variance(prices))[row] == pytest.approx(expected, rel=1e-12)
    assert np.isnan(realized_variance(prices)[-HORIZON:]).all()


def test_persistence_uses_the_last_five_known_returns() -> None:
    prices = synthetic(80)
    returns = np.diff(np.log(prices[:, 2]))
    assert trailing_five_variance(prices)[-1] == pytest.approx((returns[-5:] ** 2).mean())


# --- leakage and parity


def test_future_prices_cannot_change_a_past_forecast() -> None:
    prices, cut = synthetic(480), 400
    changed = prices.copy()
    changed[cut + 1 :] *= np.exp(np.linspace(0.2, 1.5, len(prices) - cut - 1))[:, None]
    rows = np.arange(250, cut - WINDOW + 2)  # The last origin is session `cut`.
    config = FitConfig(alpha=0.001)
    before = walk_forward(series(prices), rows, config, every=20)
    after = walk_forward(series(changed), rows, config, every=20)
    for name in ("ridge", "ewma", "ewma_scaled", "persistence"):
        np.testing.assert_array_equal(before[name], after[name])
    assert not np.array_equal(before["realized"], after["realized"])  # Outcomes did change.


def test_only_matured_outcomes_are_trained_on() -> None:
    # At row 100 the newest outcome that has fully arrived belongs to row 95.
    assert matured(100) == slice(0, 96)
    s = series(synthetic())
    unmatured = slice(len(s.future) - 50, len(s.future))
    with pytest.raises(ValueError, match="matured"):
        fit(s.features[unmatured], s.base[unmatured], s.future[unmatured], FitConfig(alpha=0.1))


def test_scaler_sees_training_rows_only() -> None:
    s = series(synthetic())
    past = slice(0, 200)
    model = fit(s.features[past], s.base[past], s.future[past], FitConfig(alpha=0.1))
    np.testing.assert_allclose(model.mean, s.features[past].mean(axis=0), rtol=1e-9)


def test_batch_and_live_features_agree() -> None:
    prices = synthetic(300)
    batch, base = feature_rows(prices)
    for row in (0, 57, 233):
        window = bars(prices)[row : row + WINDOW]
        live, live_base = feature_rows(price_arrays(window))
        # Summation order can differ in the last bit. Published estimates keep six decimals.
        np.testing.assert_allclose(live[0], batch[row], rtol=0, atol=1e-12)
        assert live_base[0] == pytest.approx(base[row], rel=1e-12)


def test_features_do_not_carry_the_volatility_level() -> None:
    prices = synthetic(200)
    louder = 100 * (prices / 100) ** 3  # Every log move is three times larger.
    np.testing.assert_allclose(feature_rows(prices)[0], feature_rows(louder)[0], atol=1e-9)
    np.testing.assert_allclose(feature_rows(prices)[1] * 9, feature_rows(louder)[1], rtol=1e-9)


def test_flat_prices_stay_finite() -> None:
    features, base = feature_rows(np.full((WINDOW, 3), 50.0))
    assert np.isfinite(features).all()
    assert annualized_pct(base)[0] == pytest.approx(1.0)


def test_bootstrap_interval_covers_a_clear_difference_and_is_repeatable() -> None:
    values = np.random.default_rng(1).normal(-1, 0.5, 600)
    low, high = block_bootstrap(values, draws=500)
    assert low < values.mean() < high < 0
    assert (low, high) == block_bootstrap(values, draws=500)


# --- artifacts


def artifact(through: int = -1) -> ModelArtifact:
    s = series(synthetic())
    return train(s, s.sessions[through], CONFIG)


def test_a_model_is_rebuilt_from_its_manifest() -> None:
    first = artifact()
    assert rebuild(first, series(synthetic())).version == first.version
    assert rebuild(first, series(synthetic(seed=8))).version != first.version


def test_an_edited_artifact_is_rejected() -> None:
    body = json.loads(artifact().model_dump_json())
    body["model"]["intercept"] += 0.5
    with pytest.raises(ValidationError, match="does not match its content"):
        ModelArtifact.model_validate(body)


def test_shipped_models_are_intact_and_only_json() -> None:
    registry = ModelRegistry(MODELS)
    assert len(registry.versions()) == 2
    for version in registry.versions():
        shipped = registry.get(version)
        # The fit really happened now. The scenario dates live in the activation log and say so.
        assert shipped.created_at > datetime(2026, 12, 1, tzinfo=UTC)
        assert shipped.data.last_label_origin < shipped.data.last_session
    assert {a.basis for a in registry.activations()} == {"fictional"}
    assert {p.suffix for p in MODELS.iterdir()} == {".json"}


def test_rollback_changes_the_present_and_not_the_past(tmp_path: Path) -> None:
    registry, old, new = ModelRegistry(tmp_path), artifact(-40), artifact()
    start = datetime(2025, 1, 1, tzinfo=UTC)

    def activation(version: str, days: int) -> Activation:
        return Activation(version=version, available_at=start + timedelta(days=days), basis="fictional", reason="test")

    with pytest.raises(KeyError):
        registry.activate(activation(old.version, 0))  # Unknown models cannot be put in service.
    registry.add(old)
    registry.add(new)
    for version, day in ((old.version, 0), (new.version, 10), (old.version, 20)):
        registry.activate(activation(version, day))

    def active(days: float) -> str | None:
        found = registry.active(start + timedelta(days=days))
        return found[0].version if found else None

    assert [active(d) for d in (-1, 0, 9.9, 10, 19, 20)] == [
        None,
        old.version,
        old.version,
        new.version,
        new.version,
        old.version,
    ]
    with pytest.raises(ValueError, match="before the latest"):
        registry.activate(activation(new.version, 5))
    with pytest.raises(KeyError):
        registry.get("../activations")


# --- estimates


@pytest.fixture
def forecaster() -> VolatilityForecaster:
    return VolatilityForecaster(ModelRegistry(MODELS))


def after_close(bar: OHLCVBar, **delta: float) -> datetime:
    return bar.timestamp.replace(hour=22) + timedelta(**delta)


def test_estimate_and_exposures(forecaster: VolatilityForecaster) -> None:
    feed = bars(synthetic(100), date(2025, 3, 10))
    estimate = forecaster(feed, after_close(feed[-1]))
    assert estimate.status == "available"
    volatility = estimate.annualized_volatility_pct
    assert volatility is not None
    assert [i.annualized_volatility_pct for i in estimate.illustration] == pytest.approx(
        [0.05 * volatility, 0.20 * volatility], abs=1e-6
    )
    assert "not been validated on single stocks" in estimate.caveat
    assert "fictional scenario" in estimate.caveat
    # Older history does not matter, so a longer feed gives the same estimate.
    assert forecaster(feed[-WINDOW:], after_close(feed[-1])) == estimate


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda f: (f, after_close(f[-1], days=5)), "stale"),
        (lambda f: (f[: WINDOW - 1], after_close(f[WINDOW - 2])), "sessions of prices are needed"),
        (lambda f: ([], after_close(f[-1])), "No price history"),
        (lambda f: ([*f[:-3], f[-4], *f[-3:]], after_close(f[-1])), "failed a check"),
        (lambda f: (f, f[-1].timestamp.replace(hour=15)), "incomplete session"),
    ],
)
def test_bad_or_stale_feeds_give_no_number(forecaster: VolatilityForecaster, change, reason: str) -> None:
    feed, as_of = change(bars(synthetic(100), date(2025, 3, 10)))
    estimate = forecaster(feed, as_of)
    assert estimate.status == "unavailable"
    assert reason in estimate.reason
    assert estimate.annualized_volatility_pct is None
    assert estimate.illustration == []


def test_a_friday_close_is_current_after_a_holiday_monday(forecaster: VolatilityForecaster) -> None:
    feed = bars(synthetic(100), date(2025, 3, 10))
    friday = next(i for i in range(len(feed) - 1, 0, -1) if feed[i].timestamp.weekday() == 4)
    tuesday_morning = feed[friday].timestamp + timedelta(days=4, hours=14)
    assert forecaster(feed[: friday + 1], tuesday_morning).status == "available"


def test_no_model_before_the_first_was_in_service(forecaster: VolatilityForecaster) -> None:
    feed = bars(synthetic(100), date(2024, 1, 1))
    estimate = forecaster(feed, after_close(feed[-1]))
    assert estimate.reason == "No model was in service at the as-of time."


# --- workflow


def test_demo_forecast_ignores_filings_and_follows_the_model_log(tmp_path: Path, capsys) -> None:
    from qfin_agent.demo import Demo

    demo = Demo(tmp_path)
    text = demo.run()
    assert "unchanged by the filing and its correction" in text
    larkfield = [r for r in demo.records if r.request.as_of.date() == date(2025, 7, 30)]
    assert len({r.forecast.model_dump_json() for r in larkfield}) == 1
    by_label = {e.label: next(r for r in demo.records if r.run_id == e.run_id) for e in demo.entries}
    current = larkfield[0].forecast
    rolled_back = by_label["31 July, model rolled back"].forecast
    assert rolled_back.price_sha256 == current.price_sha256  # Same prices, different model.
    assert rolled_back.model_version != current.model_version
    assert by_label["8 August, stale prices"].forecast.status == "unavailable"
    assert by_label["Quarter"].forecast.reason == "No price history is stored for this issuer."

    run = by_label["Raise to 20%"]
    workspace = ["--workspace", str(tmp_path)]
    child = next(r for r in demo.records if r.parent_run_id == run.run_id)
    assert child.forecast == run.forecast
    for run_id in (run.run_id, child.run_id):
        assert main(["verify", run_id, *workspace]) == 0
    newest = max(ModelRegistry(tmp_path / "models").versions())
    assert main(["models", "--rollback", newest, *workspace]) == 2  # A reason is required.
    assert main(["models", "--rollback", newest, "--reason", "drill", *workspace]) == 0
    assert "drill (observed time)" in capsys.readouterr().out
    assert main(["verify", run.run_id, *workspace]) == 0  # The past keeps the model it had.


# --- published results


def test_published_errors_follow_from_the_published_forecasts() -> None:
    final = json.loads((RESULTS / "final.json").read_text())
    with (RESULTS / "final_forecasts.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for result in final["results"]:
        mine = [r for r in rows if r["series"] == result["series"]]
        assert len(mine) == result["origins"]
        assert mine[0]["origin"] >= final["period"][0]
        for name, published in result["mae"].items():
            error = np.mean([abs(float(r[name]) - float(r["realized"])) for r in mine])
            assert error == pytest.approx(published, abs=1e-3)


def test_chosen_settings_were_fixed_before_the_locked_period() -> None:
    validation = json.loads((RESULTS / "validation.json").read_text())
    final = json.loads((RESULTS / "final.json").read_text())
    assert validation["period"][1] < final["period"][0]
    assert validation["chosen"] == final["config"]
    for path in MODELS.glob("ridge-*.json"):
        assert json.loads(path.read_text())["model"]["config"] == final["config"]
