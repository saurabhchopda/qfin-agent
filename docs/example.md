# Example runs

Written by `scripts/render_docs.py` from the runs that `uv run qfin-agent demo` stores. Nothing here is
typed by hand. Apple's figures are real. Larkfield is a fictional company with fictional prices.

## Apple, the quarter

_“Did Apple's operating margin improve in the quarter?” asked as of 2023-08-04 14:00Z_

**Yes. Operating margin improved by 29.98 basis points in the quarter ended 2023-07-01.**

27.8162% to 28.1159% on a consolidated basis. Operating income changed -0.34% and net sales changed -1.40%.

#### Calculation

| Source cell | Value (USD, scale 1,000,000) | Period | Document |
|---|---|---|---|
| Operating income | 22,998 | 3 months ended 2023-07-01 | AAPL-0000320193-23-000077 |
| Net sales | 81,797 | 3 months ended 2023-07-01 | AAPL-0000320193-23-000077 |
| Operating income | 23,076 | 3 months ended 2022-06-25 | AAPL-0000320193-23-000077 |
| Net sales | 82,959 | 3 months ended 2022-06-25 | AAPL-0000320193-23-000077 |

`10,000 x (22,998 / 81,797 - 23,076 / 82,959)` = **+29.98 bps**

#### Same filing, other period

| Period | Year earlier | Now | Change, bps |
|---|---|---|---|
| 3 months | 27.8162% | 28.1159% | +29.98 |
| 9 months | 31.0811% | 29.7263% | -135.48 |

#### Bridge

Arithmetic only. It does not say why.

| Line | Contribution, bps |
|---|---|
| Gross margin as a share of sales | +126.00 |
| Operating expenses as a share of sales | -96.02 |
| Total | +29.98 |

#### What management said

No retrieved passage states a cause for the change in consolidated operating margin. The closest passages cover: Products, Research and development, Services. They do not explain the consolidated figure on their own.

> Services gross margin percentage decreased during the third quarter of 2023 compared to the third quarter of 2022 due primarily to higher Services costs, partially offset by improved leverage. Year-over-year Services gross margin percentage decreased during the first nine months of 2023 due primarily to higher Services costs and the weakness in foreign currencies relative to the U.S. dollar, partially offset by improved leverage.
>
> *Scope: Services. Apple Inc. Form 10-Q, fiscal Q3 2023, page 17.*

> Products gross margin percentage increased during the third quarter of 2023 compared to the third quarter of 2022 due primarily to cost savings and a different Products mix, partially offset by the weakness in foreign currencies relative to the U.S. dollar and decreased leverage. Year-over-year Products gross margin percentage decreased during the first nine months of 2023 due primarily to the weakness in foreign currencies relative to the U.S. dollar and decreased leverage, partially offset by cost savings and a different Products mix.
>
> *Scope: Products. Apple Inc. Form 10-Q, fiscal Q3 2023, page 17.*

> The growth in research and development (“R&D”) expense during the third quarter and first nine months of 2023 compared to the same periods in 2022 was driven primarily by increases in headcount-related expenses.
>
> *Scope: Research and development. Apple Inc. Form 10-Q, fiscal Q3 2023, page 18.*

> Services gross margin increased during the third quarter and first nine months of 2023 compared to the same periods in 2022 due primarily to higher Services net sales, partially offset by the weakness in foreign currencies relative to the U.S. dollar and higher Services costs.
>
> *Scope: Services. Apple Inc. Form 10-Q, fiscal Q3 2023, page 17.*

#### What was available at 2023-08-04 14:00Z

| Document | Published | First usable | How we know |
|---|---|---|---|
| [Apple Inc. Form 10-Q, fiscal Q3 2023](https://www.sec.gov/Archives/edgar/data/320193/000032019323000077/R2.htm) | 2023-08-03 22:04Z | 2023-08-04 10:00Z | reconstructed_public |

#### Five-session volatility

unavailable. No price history is stored for this issuer.

Run `run-e76c1b773dfb905c` · policy `policy-1-d76a8118` · code `0.2.0`

## Apple, nine months

_“Did Apple's operating margin improve over the nine months?” asked as of 2023-08-04 14:00Z_

**No. Operating margin declined by 135.48 basis points in the 9 months ended 2023-07-01.**

31.0811% to 29.7263% on a consolidated basis. Operating income changed -7.63% and net sales changed -3.42%.

#### Calculation

| Source cell | Value (USD, scale 1,000,000) | Period | Document |
|---|---|---|---|
| Operating income | 87,332 | 9 months ended 2023-07-01 | AAPL-0000320193-23-000077 |
| Net sales | 293,787 | 9 months ended 2023-07-01 | AAPL-0000320193-23-000077 |
| Operating income | 94,543 | 9 months ended 2022-06-25 | AAPL-0000320193-23-000077 |
| Net sales | 304,182 | 9 months ended 2022-06-25 | AAPL-0000320193-23-000077 |

`10,000 x (87,332 / 293,787 - 94,543 / 304,182)` = **-135.48 bps**

#### Same filing, other period

| Period | Year earlier | Now | Change, bps |
|---|---|---|---|
| 9 months | 31.0811% | 29.7263% | -135.48 |
| 3 months | 27.8162% | 28.1159% | +29.98 |

#### Bridge

Arithmetic only. It does not say why.

| Line | Contribution, bps |
|---|---|
| Gross margin as a share of sales | +19.35 |
| Operating expenses as a share of sales | -154.82 |
| Total | -135.48 |

#### What management said

No retrieved passage states a cause for the change in consolidated operating margin. The closest passages cover: Products, Research and development, Services. They do not explain the consolidated figure on their own.

> Services gross margin percentage decreased during the third quarter of 2023 compared to the third quarter of 2022 due primarily to higher Services costs, partially offset by improved leverage. Year-over-year Services gross margin percentage decreased during the first nine months of 2023 due primarily to higher Services costs and the weakness in foreign currencies relative to the U.S. dollar, partially offset by improved leverage.
>
> *Scope: Services. Apple Inc. Form 10-Q, fiscal Q3 2023, page 17.*

> Products gross margin percentage increased during the third quarter of 2023 compared to the third quarter of 2022 due primarily to cost savings and a different Products mix, partially offset by the weakness in foreign currencies relative to the U.S. dollar and decreased leverage. Year-over-year Products gross margin percentage decreased during the first nine months of 2023 due primarily to the weakness in foreign currencies relative to the U.S. dollar and decreased leverage, partially offset by cost savings and a different Products mix.
>
> *Scope: Products. Apple Inc. Form 10-Q, fiscal Q3 2023, page 17.*

> The growth in research and development (“R&D”) expense during the third quarter and first nine months of 2023 compared to the same periods in 2022 was driven primarily by increases in headcount-related expenses.
>
> *Scope: Research and development. Apple Inc. Form 10-Q, fiscal Q3 2023, page 18.*

> Services gross margin increased during the third quarter and first nine months of 2023 compared to the same periods in 2022 due primarily to higher Services net sales, partially offset by the weakness in foreign currencies relative to the U.S. dollar and higher Services costs.
>
> *Scope: Services. Apple Inc. Form 10-Q, fiscal Q3 2023, page 17.*

#### What was available at 2023-08-04 14:00Z

| Document | Published | First usable | How we know |
|---|---|---|---|
| [Apple Inc. Form 10-Q, fiscal Q3 2023](https://www.sec.gov/Archives/edgar/data/320193/000032019323000077/R2.htm) | 2023-08-03 22:04Z | 2023-08-04 10:00Z | reconstructed_public |

#### Five-session volatility

unavailable. No price history is stored for this issuer.

Run `run-f860a4eb14ed6ee7` · policy `policy-1-d76a8118` · code `0.2.0`

## Larkfield (fictional), as its report and correction arrive

| New York time | Answer |
|---|---|
| 16:00 | I can't answer yet. No eligible evidence covers Q2 of fiscal 2025. |
| 16:06 | I can't answer yet. No eligible evidence covers Q2 of fiscal 2025. |
| 16:07 | No. Operating margin declined by 200.00 basis points in the quarter ended 2025-06-30. 12.0000% to 10.0000% on a consolidated basis. Operating income changed +4.17% and net sales changed +25.00%. |
| 16:08 | No. Operating margin declined by 200.00 basis points in the quarter ended 2025-06-30. 12.0000% to 10.0000% on a consolidated basis. Operating income changed +4.17% and net sales changed +25.00%. |
| 16:21 | No. Operating margin declined by 200.00 basis points in the quarter ended 2025-06-30. 12.0000% to 10.0000% on a consolidated basis. Operating income changed +4.17% and net sales changed +25.00%. |
| 16:22 | No. Operating margin declined by 300.00 basis points in the quarter ended 2025-06-30. 12.0000% to 9.0000% on a consolidated basis. Operating income changed -6.25% and net sales changed +25.00%. |

## Larkfield (fictional), raise a 5% holding to 20%

_“Did Larkfield's operating margin improve in Q2 2025?” asked as of 2025-07-30 20:08Z_

**No. Operating margin declined by 200.00 basis points in the quarter ended 2025-06-30.**

12.0000% to 10.0000% on a consolidated basis. Operating income changed +4.17% and net sales changed +25.00%.

#### Calculation

| Source cell | Value (USD, scale 1,000,000) | Period | Document |
|---|---|---|---|
| Operating income | 25 | 3 months ended 2025-06-30 | LARKFIELD-2025Q2-v1 |
| Net sales | 250 | 3 months ended 2025-06-30 | LARKFIELD-2025Q2-v1 |
| Operating income | 24 | 3 months ended 2024-06-30 | LARKFIELD-2024Q2-v1 |
| Net sales | 200 | 3 months ended 2024-06-30 | LARKFIELD-2024Q2-v1 |

`10,000 x (25 / 250 - 24 / 200)` = **-200.00 bps**

#### What management said

Management states a cause for the change in consolidated operating margin.

> Consolidated operating margin decreased to 10.0% in the second quarter of 2025 from 12.0% a year earlier, primarily due to launch costs for the L2 sensor line.
>
> *Scope: consolidated. Larkfield Instruments quarterly report, Q2 2025.*

> Services gross margin percentage increased during the second quarter of 2025 due to higher utilization of field engineers.
>
> *Scope: Services. Larkfield Instruments quarterly report, Q2 2025.*

#### What was available at 2025-07-30 20:08Z

| Document | Published | First usable | How we know |
|---|---|---|---|
| Larkfield Instruments quarterly report, Q2 2024 | 2024-07-31 20:05Z | 2024-07-31 20:07Z | fictional |
| Larkfield Instruments quarterly report, Q2 2025 | 2025-07-30 20:05Z | 2025-07-30 20:07Z | fictional |

#### Exposure: block

| Current | Proposed | Approved | Filled |
|---|---|---|---|
| 5% | 20% | none | no order placed |

| Rule | Result | Detail |
|---|---|---|
| POSITION_CAP | fail | Proposed position 20.00% exceeds the 15.00% limit. |
| GROSS_CAP | pass | Projected gross exposure 80.00% is within the 100.00% limit. |
| DRAWDOWN_LIMIT | pass | Current drawdown 0.00% is within the 20.00% limit. |

#### Five-session volatility

20.4% annualized. Estimated from 67 sessions of prices through 2025-07-29.

Hypothetical account holding only this stock and cash, not the portfolio above.

| Weight in stock | Account volatility |
|---|---|
| 5% | 1.0% |
| 20% | 4.1% |

Model `ridge-20181231-dd6205ee`. Price-only estimate from a model fitted on a US stock index. It has not been validated on single stocks and says nothing about direction or return. The model's service date is part of a fictional scenario.

Run `run-05d27f38f9f9bc74` · policy `policy-1-d76a8118` · code `0.2.0`

## The same run under a 25% cap

_“Did Larkfield's operating margin improve in Q2 2025?” asked as of 2025-07-30 20:08Z_

**No. Operating margin declined by 200.00 basis points in the quarter ended 2025-06-30.**

12.0000% to 10.0000% on a consolidated basis. Operating income changed +4.17% and net sales changed +25.00%.

#### Calculation

| Source cell | Value (USD, scale 1,000,000) | Period | Document |
|---|---|---|---|
| Operating income | 25 | 3 months ended 2025-06-30 | LARKFIELD-2025Q2-v1 |
| Net sales | 250 | 3 months ended 2025-06-30 | LARKFIELD-2025Q2-v1 |
| Operating income | 24 | 3 months ended 2024-06-30 | LARKFIELD-2024Q2-v1 |
| Net sales | 200 | 3 months ended 2024-06-30 | LARKFIELD-2024Q2-v1 |

`10,000 x (25 / 250 - 24 / 200)` = **-200.00 bps**

#### What management said

Management states a cause for the change in consolidated operating margin.

> Consolidated operating margin decreased to 10.0% in the second quarter of 2025 from 12.0% a year earlier, primarily due to launch costs for the L2 sensor line.
>
> *Scope: consolidated. Larkfield Instruments quarterly report, Q2 2025.*

> Services gross margin percentage increased during the second quarter of 2025 due to higher utilization of field engineers.
>
> *Scope: Services. Larkfield Instruments quarterly report, Q2 2025.*

#### What was available at 2025-07-30 20:08Z

| Document | Published | First usable | How we know |
|---|---|---|---|
| Larkfield Instruments quarterly report, Q2 2024 | 2024-07-31 20:05Z | 2024-07-31 20:07Z | fictional |
| Larkfield Instruments quarterly report, Q2 2025 | 2025-07-30 20:05Z | 2025-07-30 20:07Z | fictional |

#### Exposure: approve

| Current | Proposed | Approved | Filled |
|---|---|---|---|
| 5% | 20% | 20% | no order placed |

| Rule | Result | Detail |
|---|---|---|
| POSITION_CAP | pass | Proposed position 20.00% is within the 25.00% limit. |
| GROSS_CAP | pass | Projected gross exposure 80.00% is within the 100.00% limit. |
| DRAWDOWN_LIMIT | pass | Current drawdown 0.00% is within the 20.00% limit. |

Changed: `max_position_weight` 15% to 25%.

#### Five-session volatility

20.4% annualized. Estimated from 67 sessions of prices through 2025-07-29.

Hypothetical account holding only this stock and cash, not the portfolio above.

| Weight in stock | Account volatility |
|---|---|
| 5% | 1.0% |
| 20% | 4.1% |

Model `ridge-20181231-dd6205ee`. Price-only estimate from a model fitted on a US stock index. It has not been validated on single stocks and says nothing about direction or return. The model's service date is part of a fictional scenario.

Run `run-a1584765a6fa5d6a` · policy `policy-1-be8b11bc` · code `0.2.0`
