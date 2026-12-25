"""Volatility experiment and model training on real index prices.

    uv run python scripts/volatility.py select      # validation period only
    uv run python scripts/volatility.py final       # locked period, once settings are chosen
    uv run python scripts/volatility.py check       # recompute the locked results and compare
    uv run python scripts/volatility.py train       # write the shipped model artifacts
    uv run python scripts/volatility.py rebuild     # refit both artifacts from their manifests and compare
    uv run --with scikit-learn==1.8.0 python scripts/volatility.py tree    # optional tree trial, validation only

The first command downloads one 1 MB file from PyPI into data/ and checks its hash.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from itertools import product
from pathlib import Path

import numpy as np

from qfin_agent.forecast.features import FEATURES, FLOOR, HORIZON, annualized_pct
from qfin_agent.forecast.model import FitConfig, load_artifact
from qfin_agent.forecast.training import (
    REFIT_EVERY,
    Series,
    block_bootstrap,
    fetch,
    load_series,
    matured,
    rebuild,
    train,
    walk_forward,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evals" / "volatility"
MODELS = ROOT / "src" / "qfin_agent" / "bundled" / "models"
VALIDATION, LOCKED = ("2007-01-01", "2014-12-31"), ("2015-01-01", "2018-12-31")
BASELINES = ("persistence", "ewma", "ewma_scaled")
GROUPS = {"returns": FEATURES[:3], "returns_range": FEATURES[:5], "all": FEATURES}
TRAINED_THROUGH = (date(2014, 12, 31), date(2018, 12, 31))


def mae(forecasts: dict[str, np.ndarray], name: str) -> float:
    return float(np.abs(forecasts[name] - forecasts["realized"]).mean())


def write(name: str, body: dict) -> None:
    (RESULTS / name).write_text(json.dumps(body, indent=2) + "\n", "utf-8")


def chosen() -> FitConfig:
    return FitConfig(**json.loads((RESULTS / "validation.json").read_text("utf-8"))["chosen"])


def select(package: Path) -> None:
    series = load_series(package, "sp500")
    rows = series.rows(*VALIDATION)
    trials = []
    for (group, features), window, alpha in product(
        GROUPS.items(), (None, 756, 1260, 2016), (0.0001, 0.001, 0.01, 0.1, 1.0)
    ):
        config = FitConfig(alpha=alpha, window=window, features=features)
        forecasts = walk_forward(series, rows, config)
        trials.append({"group": group, "window": window, "alpha": alpha, "mae": round(mae(forecasts, "ridge"), 4)})
    best = min(trials, key=lambda t: (t["mae"], -t["alpha"]))
    config = FitConfig(alpha=best["alpha"], window=best["window"], features=GROUPS[best["group"]])
    forecasts = walk_forward(series, rows, config)
    write(
        "validation.json",
        {
            "period": VALIDATION,
            "origins": len(rows),
            "chosen": config.model_dump(),
            "mae": {name: round(mae(forecasts, name), 4) for name in ("ridge", *BASELINES)},
            "trials": trials,
        },
    )
    print(json.dumps(best), {n: round(mae(forecasts, n), 3) for n in ("ridge", *BASELINES)})


def tree(package: Path) -> None:
    """Same rows, features and refit dates, with gradient-boosted trees."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    series = load_series(package, "sp500")
    rows = series.rows(*VALIDATION)
    ridge = mae(walk_forward(series, rows, chosen()), "ridge")
    trials = []
    for leaves, rate in product((4, 8, 16), (0.03, 0.1)):
        out = np.empty(len(rows))
        for start in range(0, len(rows), REFIT_EVERY):
            block = rows[start : start + REFIT_EVERY]
            past = matured(int(block[0]))
            target = np.log(np.maximum(series.future[past], FLOOR) / series.base[past]) / 2
            model = HistGradientBoostingRegressor(
                max_leaf_nodes=leaves, learning_rate=rate, max_iter=100, min_samples_leaf=40, random_state=0
            ).fit(series.features[past], target)
            out[start : start + REFIT_EVERY] = series.base[block] * np.exp(2 * model.predict(series.features[block]))
        error = float(np.abs(annualized_pct(out) - annualized_pct(series.future[rows])).mean())
        trials.append({"max_leaf_nodes": leaves, "learning_rate": rate, "mae": round(error, 4)})
    best = min(trials, key=lambda t: t["mae"])
    improvement = round(ridge - best["mae"], 4)
    decision = "shipped" if improvement >= 0.1 else "not shipped"
    write(
        "tree_trial.json",
        {"period": VALIDATION, "ridge_mae": round(ridge, 4), "trials": trials, "best": best}
        | {"improvement_over_ridge": improvement, "required": 0.1, "decision": decision},
    )
    print(best, "ridge", round(ridge, 4), decision)


def summarize(series: Series, config: FitConfig) -> tuple[dict, list[dict]]:
    rows = series.rows(*LOCKED)
    f = walk_forward(series, rows, config)
    days = series.days[rows]
    errors = {n: np.abs(f[n] - f["realized"]) for n in ("ridge", *BASELINES)}
    paired = {}
    for name in BASELINES:
        d = errors["ridge"] - errors[name]
        low, high = block_bootstrap(d)
        spaced = [d[k::HORIZON] for k in range(HORIZON)]
        paired[name] = {
            "mean_difference": round(float(d.mean()), 4),
            "interval_95": [round(low, 4), round(high, 4)],
            "ridge_better_on": f"{int((d < 0).sum())}/{len(d)}",
            "non_overlapping": [{"origins": len(s), "mean_difference": round(float(s.mean()), 4)} for s in spaced],
        }
    edges = np.quantile(f["realized"], [1 / 3, 2 / 3, 0.95])
    regimes = np.digitize(f["realized"], edges)
    years = days.astype("datetime64[Y]").astype(int) + 1970

    def cut(mask: np.ndarray) -> dict:
        return {"origins": int(mask.sum()), "mae": {n: round(float(e[mask].mean()), 3) for n, e in errors.items()}}

    worst = np.argsort(-errors["ridge"])[:5]
    summary = {
        "series": series.name,
        "origins": len(rows),
        "first_origin": str(days[0]),
        "last_origin": str(days[-1]),
        "mae": {n: round(float(e.mean()), 4) for n, e in errors.items()},
        "bias": {n: round(float((f[n] - f["realized"]).mean()), 4) for n in errors},
        "ridge_minus_baseline": paired,
        "by_year": {str(y): cut(years == y) for y in np.unique(years)},
        "by_realized_volatility": {
            name: cut(regimes == k)
            for k, name in enumerate(("lowest third", "middle third", "upper third to 95%", "top 5%"))
        },
        "largest_ridge_misses": [
            {"origin": str(days[i])} | {n: round(float(f[n][i]), 1) for n in ("realized", "ridge", *BASELINES)}
            for i in worst
        ],
    }
    table = [
        {"series": series.name, "origin": str(days[i])}
        | {n: f"{f[n][i]:.4f}" for n in ("realized", "ridge", *BASELINES)}
        for i in range(len(rows))
    ]
    return summary, table


def final(package: Path) -> None:
    config = chosen()
    results, table = [], []
    for name in ("sp500", "nasdaq"):
        summary, rows = summarize(load_series(package, name), config)
        results.append(summary)
        table += rows
        print(
            name,
            summary["mae"],
            {k: (v["mean_difference"], v["interval_95"]) for k, v in summary["ridge_minus_baseline"].items()},
        )
    write("final.json", {"period": LOCKED, "config": config.model_dump(), "results": results})
    with (RESULTS / "final_forecasts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def train_models(package: Path) -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    series = load_series(package, "sp500")
    for last in TRAINED_THROUGH:
        artifact = train(series, last, chosen())
        path = MODELS / f"{artifact.version}.json"
        if not path.exists():
            path.write_text(artifact.model_dump_json(indent=2) + "\n", "utf-8")
        print(artifact.version, artifact.model.rows)


def rebuild_models(package: Path) -> None:
    series = load_series(package, "sp500")
    for path in sorted(MODELS.glob("ridge-*.json")):
        artifact = load_artifact(path)
        again = rebuild(artifact, series)
        if again.version == artifact.version:
            print(f"{artifact.version} reproduced exactly from its manifest")
            continue
        # Another processor or linear algebra library may round the last stored digit differently.
        ours, theirs = ([*a.model.mean, *a.model.scale, *a.model.coefficients] for a in (artifact, again))
        if again.data != artifact.data or not np.allclose(ours, theirs, rtol=1e-7, atol=1e-10):
            raise SystemExit(f"{artifact.version} did not reproduce, got {again.version}")
        print(f"{artifact.version} reproduced from its manifest to 7 digits, with a different hash")


def check(package: Path) -> None:
    """Recompute the locked results without writing them and compare with the published errors."""
    published = json.loads((RESULTS / "final.json").read_text("utf-8"))
    for result in published["results"]:
        summary, _ = summarize(load_series(package, result["series"]), chosen())
        for name, value in result["mae"].items():
            if abs(summary["mae"][name] - value) > 0.0005:
                raise SystemExit(f"{result['series']} {name}: published {value}, got {summary['mae'][name]}")
        print(f"{result['series']}: published errors reproduced on {summary['origins']} origins")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = {"select": select, "tree": tree, "final": final, "check": check}
    commands |= {"train": train_models, "rebuild": rebuild_models}
    parser.add_argument("command", choices=commands)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="Folder for the downloaded file.")
    args = parser.parse_args()
    commands[args.command](fetch(args.data))


if __name__ == "__main__":
    main()
