# Volatility experiment results

Protocol: [PROTOCOL.md](PROTOCOL.md). Numbers come from [final.json](final.json), every forecast is in
[final_forecasts.csv](final_forecasts.csv), and `uv run python scripts/volatility.py final` recomputes
both from pinned data.

## Finding

**The ridge model was more accurate on average and failed when volatility jumped.** On 1,001 locked
S&P 500 origins from January 2015 to December 2018, its mean absolute error was 3.82 annualized
volatility points.

| Method | S&P 500 | Ridge minus method, 95% interval | NASDAQ | Ridge minus method, 95% interval |
|---|---:|---:|---:|---:|
| Ridge | **3.82** | | **4.70** | |
| EWMA, rescaled on past data | 4.26 | −0.44 (−0.76 to −0.15) | 4.94 | −0.23 (−0.56 to +0.06) |
| EWMA | 4.55 | −0.73 (−1.18 to −0.32) | 5.26 | −0.56 (−1.02 to −0.13) |
| Last five sessions | 4.93 | −1.12 (−1.44 to −0.78) | 5.94 | −1.24 (−1.60 to −0.88) |

- **Part of the gain is only bias correction.** Multiplying EWMA by one fitted constant recovers
  0.29 of the 0.73 points on the S&P 500. Against that fairer baseline the NASDAQ interval includes zero.
- **Overlap does not explain it.** On each of the five non-overlapping subsets of about 200 origins,
  ridge beats all three baselines, by 0.36 to 0.52 points against rescaled EWMA on the S&P 500.
- **It wins on 55% of days against rescaled EWMA,** so the average hides many days on which it loses.

## Where it fails

| S&P 500 origins, grouped by what then happened | Origins | Ridge | EWMA rescaled | EWMA | Last five |
|---|---:|---:|---:|---:|---:|
| Calmest third | 334 | 2.29 | 3.02 | 4.22 | 3.32 |
| Middle third | 333 | 2.70 | 2.76 | 3.10 | 3.78 |
| Upper third to 95% | 283 | 4.54 | 4.64 | 4.29 | 6.05 |
| Most volatile 5% | 51 | 17.19 | 19.99 | 17.61 | 16.91 |

These groups use the outcome, so they describe errors and cannot be known in advance.

The five largest misses are origins just before 24 August 2015 and 5 February 2018. On 19 August 2015
the model said 10.3% and the next five sessions realized 49.0%. No method here saw it coming: all said
10.4% or less. Overall ridge forecasts are 0.97 points too low. **Do not use this estimate as a risk
limit.**

## Choices made on 2007 to 2014 only

- Penalty 0.001, a sliding window of 2,016 sessions and all six features, from 60 combinations.
  Validation error 5.20 points, against 5.74 for rescaled EWMA.
- **Boosted trees were tried and rejected.** The best of six settings reached 5.28, worse than ridge
  ([tree_trial.json](tree_trial.json)).

## Shipped models

Two versions ship as JSON, fitted through 2014-12-31 and 2018-12-31. Each file lists its data hash,
training dates and settings. `scripts/volatility.py rebuild` refits both and gets the same content hash.
The results above score a model refitted every 63 sessions, not either frozen file.

## Limits

- Two US indexes that move together, 1999 to 2018. Nothing after 2018 and no single stocks.
- The analyst view applies the model to a fictional stock to show how the feature works. That estimate
  has no measured accuracy.
- Volatility accuracy is not an investment return, and none is claimed.
