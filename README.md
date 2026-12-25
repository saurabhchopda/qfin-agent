# qfin-agent

> **Did Apple's operating margin improve?**
>
> In the quarter ended 1 July 2023, yes: **+29.98 basis points**.
> Over the nine months ended the same day, no: **−135.48 basis points**.
> Same filing, opposite answers. If the question doesn't say which, qfin-agent asks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/apple-dark.png">
  <img src="docs/images/apple-light.png" alt="Analyst page: operating margin improved by 29.98 basis points in the quarter, with the four source cells and a bridge of +126.00 and −96.02">
</picture>

Every number opens its source. Here they are the four operating income and net sales cells in
[Apple's 10-Q](https://www.sec.gov/Archives/edgar/data/320193/000032019323000077/R2.htm), also stored
[as shipped](src/qfin_agent/bundled/documents/aapl-2023q3.csv). [Read the full answers](docs/example.md).

## Run it

You need [uv](https://docs.astral.sh/uv/). The demo uses no API key and no network after installation.

```bash
uv sync --locked
uv run qfin-agent demo
```

Then open `qfin-output/index.html`.

**One measured finding: the simpler search won.** On 35 held-out questions over real 10-K text, BM25
keyword search gave 10 fully supported answers. Adding embeddings gave 7. The gap is small enough to
be chance (p = 0.45), so it is no proof that BM25 is better, but it is no reason to add an embedding
model either. [Results](evals/RESULTS.md).

## What the demo shows

| Case | Data | Result |
|---|---|---|
| A. Two honest answers | Real Apple 10-Q | Exact margins, a reconciled bridge, and no claimed cause where management gave none |
| B. A report, then a correction | Fictional | At 16:06 it abstains, at 16:08 it says −200 bps, at 16:22 −300 bps. Asking again as of 16:08 returns the identical 16:08 record |
| C. Raise a 5% holding to 20% | Fictional | Blocked by a 15% cap. A 25% cap creates a linked scenario. No order exists in either |
| Volatility forecast | Fictional prices, model fitted on real index data | Unmoved by filings, refused when prices are stale, traceable through a model rollback |
| Model outage | Simulated | The failure is shown and the numbers don't change |

## How it works

```mermaid
flowchart LR
  Q["Question + as-of time"] --> I["Interpret<br/>or ask back"]
  S[("Append-only evidence<br/>publication and first-usable times")] -->|"only what was usable then"| E["Eligible view"]
  I --> E
  E --> M["Exact margin<br/>and bridge"]
  E --> R["BM25 passages<br/>labelled by scope"]
  E --> V["Price-only<br/>volatility forecast"]
  M --> P["Deterministic<br/>exposure policy"]
  M & R & V & P --> O["Write-once<br/>run record"]
  O --> C["CLI, API and page"]
  R -.->|"optional"| L["Language model<br/>quotations checked"]
  L -.-> O
```

- **Time comes first.** Documents and prices that weren't usable at the as-of time are removed in SQL,
  before anything is ranked, counted or cached.
- **Arithmetic is code.** Margins use exact decimals. No language model produces a number or sees the
  policy step.
- **One record.** The command line, API and page all show the same stored run. Its ID is a hash of the
  request, evidence, model and policy versions.

## Measured results

| Experiment | Result | Detail |
|---|---|---|
| Retrieval, 35 held-out questions | BM25 10, embeddings 9, hybrid 7 fully supported | [Results](evals/RESULTS.md), [protocol](evals/PROTOCOL.md) |
| Checking each quotation, same evidence | 10 supported answers against 3 (p = 0.016), but 3 wrong answers to 10 unanswerable questions against 1 | [Results](evals/RESULTS.md) |
| Margin arithmetic on real SEC facts | 12/12. The first run got 11/12 and exposed a defect, now fixed | [Cases](evals/results/cases.jsonl) |
| Five-session volatility, 1,001 locked days | Error of 3.82 points against 4.26 for the best baseline | [Results](evals/volatility/RESULTS.md), [protocol](evals/volatility/PROTOCOL.md) |
| Local API, one user | Median 3.7 ms for a margin answer, 7.7 ms with forecast and policy | [Performance](docs/performance.json) |

The protocols and settings were committed before the held-out questions and the locked period were
scored.

### Where simpler won

- **BM25 stayed** over dense and hybrid search. They were about 20 times slower per query and no more
  accurate.
- **Ridge regression stayed** over boosted trees, which did slightly worse on validation data.
- **One bounded model call** replaced a graph of debating agents that never read each other's output.
  [What was wrong with the first version](docs/DEFECTS.md).

## Reproduce it in five minutes

```bash
uv run qfin-agent evaluate --check
uv run python scripts/volatility.py check
uv run python scripts/volatility.py rebuild
uv run pytest -q
```

The first command replays recorded embedding and reader scores and compares every published retrieval
result. The next two download one 1 MB price file, check its hash, recompute the locked errors and
refit both shipped models. Browser tests are skipped if Chromium isn't installed.
[`notebooks/demo.ipynb`](notebooks/demo.ipynb) walks through one answer by hand.

## Use it

```bash
uv run qfin-agent ask "Did Apple's operating margin improve in the quarter?" --as-of 2023-08-04T10:00:00-04:00
uv run qfin-agent serve
```

`serve` puts the page on <http://localhost:8000> and the API under `/v1/runs`
([schema](docs/openapi.json)). It has no login, so it listens only on your machine.

In a container with no network:

```bash
docker build -t qfin-agent . && docker run --rm --network none qfin-agent
```

Optional live features read `.env` (see [`.env.example`](.env.example)):

- `refresh AAPL --accession …` adds a filing's numbers from SEC, or checks a stored one against SEC.
- `ask --commentary model` adds model-written text. Any claim without an exact quotation is rejected.
- `research TICKER` reads news and prices. With `--backtest` or `--rolling` it simulates a price-only rule.

## When something goes wrong

| Problem | What happens and what to do |
|---|---|
| Prices stop arriving | The forecast becomes unavailable and names the last session. It resumes with fresh prices |
| A model version misbehaves | Run `qfin-agent models --rollback VERSION --reason "…"`. Earlier runs keep the model they used |
| A stored run is in doubt | `qfin-agent verify RUN_ID` recomputes it and compares every field |
| A filing was wrong | Add the correction as a new revision. Stored evidence can't be edited, and old answers stay as they were |
| A language model fails | The page says so and shows the attempts. The numbers don't depend on it |
| The output folder is damaged | Copy `qfin-output/runs` elsewhere, delete the folder and run the demo again |

## Limits

- **It is not reliable enough to answer text questions alone.** The best system fully supported 29% of
  held-out answers. Most misses quoted a real sentence that didn't answer the question.
- **The evaluation labels were written by a language model** and checked by code, not by a person. No
  language model was run as an answerer, so that comparison is reported as unrun.
- **The volatility model misses jumps.** On 19 August 2015 it said 10.3% and 49.0% followed. It was
  tested on two US indexes to 2018, never on single stocks, and says nothing about returns.
- **Coverage is small:** one real Apple filing and one fictional company ship with it. `refresh` adds
  numbers but no management text.
- **Historical availability is reconstructed** from SEC acceptance times and marked that way. Nothing
  here observed those filings arrive.
- Research software. It places no orders, has never managed money and is not investment advice.
