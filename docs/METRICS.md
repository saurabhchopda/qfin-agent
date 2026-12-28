# Comparative measures

Generated from the metric registry by `scripts/render_docs.py`. A direction describes the
ordering of a comparison. It is not an investment preference. See [Data](DATA.md) for
time alignment, statement scope and handling of missing inputs.

## Revenue

`revenue` v1 · USD · higher

Sum of total revenue

Inputs include `revenue`.

- Includes acquisitions and extra weeks.
- Consolidated USD statements only.

## Gross margin

`gross_margin` v1 · fraction · higher

(Revenue - cost of revenue) ÷ revenue

Inputs include `revenue`, `cost_of_revenue`.

- Cost classifications differ. Total revenue can include membership fees.
- Consolidated USD statements only.

## Operating margin

`operating_margin` v1 · fraction · higher

Operating income ÷ revenue

Inputs include `operating_income`, `revenue`.

- Includes one-off items.
- Consolidated USD statements only.

## Net margin

`net_margin` v1 · fraction · higher

Net income ÷ revenue

Inputs include `net_income`, `revenue`.

- Includes tax effects and investment gains.
- Consolidated USD statements only.

## Operating cash flow

`operating_cash_flow` v1 · USD · higher

Sum of operating cash flows

Inputs include `operating_cash_flow`.

- Affected by working capital timing.
- Consolidated USD statements only.

## Capital expenditure

`capital_expenditure` v1 · USD · neutral

Sum of cash capital expenditures

Inputs include `capital_expenditure`.

- Cash paid for property and equipment excludes assets acquired under finance leases.
- Consolidated USD statements only.

## Free cash flow

`free_cash_flow` v1 · USD · higher

Operating cash flow less capital expenditure

Inputs include `operating_cash_flow`, `capital_expenditure`.

- Non-GAAP measure. Cash paid for property and equipment excludes assets acquired under finance leases.
- Consolidated USD statements only.

## Free cash flow margin

`free_cash_flow_margin` v1 · fraction · higher

(Operating cash flow - capital expenditure) ÷ revenue

Inputs include `operating_cash_flow`, `capital_expenditure`, `revenue`.

- Non-GAAP measure. Cash paid for property and equipment excludes assets acquired under finance leases.
- Consolidated USD statements only.

## Capex intensity

`capex_intensity` v1 · fraction · neutral

Capital expenditure ÷ revenue

Inputs include `capital_expenditure`, `revenue`.

- Cash paid for property and equipment excludes assets acquired under finance leases.
- Consolidated USD statements only.

## Cash conversion

`cash_conversion` v1 · times · neutral

Operating cash flow ÷ net income

Inputs include `operating_cash_flow`, `net_income`.

- Non-operating gains can distort this measure. Requires positive net income.
- Consolidated USD statements only.

## R&D intensity

`rnd_intensity` v1 · fraction · neutral

Research and development ÷ revenue

Inputs include `research_development`, `revenue`.

- Excludes capitalized development.
- Consolidated USD statements only.

## Current ratio

`current_ratio` v1 · times · neutral

Current assets ÷ current liabilities

Inputs include `current_assets`, `current_liabilities`.

- Fast-moving retailers can operate with low ratios.
- Consolidated USD statements only.

## Inventory turnover

`inventory_turnover` v1 · times · higher

Cost of revenue ÷ average inventory

Inputs include `cost_of_revenue`, `inventory`, `revenue`.

- Compare within an industry. Five balances or two for all. Requires inventory of at least 1% of sales.
- Consolidated USD statements only.

## Operating working capital

`operating_working_capital` v1 · fraction · neutral

(Receivables + inventory - payables) ÷ revenue

Inputs include `receivables`, `inventory`, `payables`, `revenue`.

- Seasonal balances at the reporting date.
- Consolidated USD statements only.
