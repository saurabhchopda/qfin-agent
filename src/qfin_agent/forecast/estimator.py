"""Turn eligible price bars into one volatility estimate, or say why there is none."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta

from qfin_agent.data.sessions import NEW_YORK, SessionDataError, session_close, validate_daily_bars
from qfin_agent.forecast.contracts import ExposureIllustration, VolatilityEstimate
from qfin_agent.forecast.features import WINDOW, feature_rows, price_arrays
from qfin_agent.forecast.registry import ModelRegistry
from qfin_agent.models.schemas import OHLCVBar
from qfin_agent.runs import digest

EXPOSURES = (0.05, 0.20)
MAX_AGE = timedelta(days=4)  # A Friday close is still current on the Tuesday after a holiday Monday.
CAVEAT = (
    "Price-only estimate from a model fitted on a US stock index. It has not been validated on single stocks "
    "and says nothing about direction or return."
)


class VolatilityForecaster:
    """Uses only prices and the model that was in service at the as-of time. Filings are not an input."""

    def __init__(self, registry: ModelRegistry):
        self._registry = registry

    def __call__(self, bars: Sequence[OHLCVBar], as_of: datetime) -> VolatilityEstimate:
        if not bars:
            return _unavailable("No price history is stored for this issuer.")
        last = bars[-1].timestamp.date()
        window = bars[-WINDOW:]
        fingerprint = digest([b.model_dump(mode="json") for b in window])
        if len(window) < WINDOW:
            return _unavailable(f"{WINDOW} sessions of prices are needed and {len(window)} are available.")
        try:
            validate_daily_bars(window, as_of=as_of)
        except SessionDataError as exc:
            return _unavailable(f"The price feed failed a check: {exc}.")
        if as_of - session_close(bars[-1]) > MAX_AGE:
            days = (as_of.astimezone(NEW_YORK).date() - last).days
            return _unavailable(
                f"The price feed is stale: its last session is {last}, {days} days before the as-of time."
            )
        active = self._registry.active(as_of)
        if active is None:
            return _unavailable("No model was in service at the as-of time.")
        artifact, activation = active
        features, base = feature_rows(price_arrays(window))
        volatility = round(float(artifact.predict_pct(features, base)[0]), 6)
        note = " The model's service date is part of a fictional scenario." if activation.basis == "fictional" else ""
        return VolatilityEstimate(
            status="available",
            reason=f"Estimated from {WINDOW} sessions of prices through {last}.",
            annualized_volatility_pct=volatility,
            last_session=last,
            price_sha256=fingerprint,
            model_version=artifact.version,
            model_available_at=activation.available_at,
            illustration=[
                ExposureIllustration(stock_weight=w, annualized_volatility_pct=round(w * volatility, 6))
                for w in EXPOSURES
            ],
            caveat=CAVEAT + note,
        )


def _unavailable(reason: str) -> VolatilityEstimate:
    return VolatilityEstimate(status="unavailable", reason=reason)
