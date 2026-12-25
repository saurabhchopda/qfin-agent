# Volatility experiment protocol

Written and committed before the locked period was scored.

**Question.** Does a regularized regression on past prices forecast the next five sessions' realized
volatility better than two simple rules?

**Target.** `100 * sqrt(252/5 * sum of the next five squared daily log returns)`, in annualized
percentage points. Close-to-close, price index, no dividends.

**Data.** Daily S&P 500 high, low and close, 1999-01-04 to 2018-12-31, 5,031 sessions, read from the
open-source `arch` 7.2.0 package on PyPI. The file is pinned by SHA-256 and not redistributed. The
NASDAQ Composite from the same file is a second series. The two markets move together, so agreement
between them is weak confirmation.

| Period | Dates | Use |
|---|---|---|
| Training start | 1999-01-04 to 2006-12-31 | First fits |
| Validation | 2007-01-01 to 2014-12-31 | Every choice below |
| Locked | 2015-01-01 to 2018-12-31 | Scored once |

An origin belongs to a period only if its whole five-session outcome also ends inside it.

**Methods**

- `persistence`: the target formula over the last five sessions.
- `ewma`: RiskMetrics decay 0.94 over the last 66 returns.
- `ewma_scaled`: `ewma` times one constant fitted on past data. It separates bias correction from
  what the features add.
- `ridge`: predicts the log ratio of future to EWMA volatility from six log-ratio features
  (5, 22 and 66 session return volatility; 5 and 22 session high-low range volatility; five-session
  downside move). Features carry no absolute volatility level.

**Walk-forward.** Refit every 63 sessions. A fit uses only origins whose five-session outcome is
already known, and standardizes with those rows only.

**Chosen on validation MAE for the S&P 500:** ridge penalty (0.0001, 0.001, 0.01, 0.1, 1), training
window (all, 756, 1260 or 2016 rows) and feature group (returns, returns plus range, all six). A
gradient-boosted tree on the same features is tried on validation only. It ships only if it lowers
validation MAE by at least 0.1 points, because it adds a dependency.

**Primary measure.** Mean absolute error in annualized volatility points on the locked period, ridge
minus each baseline on identical dates. 95% interval from a circular block bootstrap, 21-session
blocks, 5,000 draws, seed 20181231.

**Also reported.** Bias, results by year and by volatility regime, the largest misses, and the same
comparison on each of the five non-overlapping subsets of origins.

**What this cannot show.** Investment returns, single-stock accuracy, or behavior after 2018.
