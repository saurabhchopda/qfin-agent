# QFin Agent 0.3.0

**Apple's quarterly operating income fell. Did its operating margin also decline?**

No. Net sales fell faster than operating income. Quarterly operating margin rose **29.98 basis
points** year over year, while the nine-month margin fell **135.48 basis points**. The statements
explain the arithmetic. The filing also contradicts the suggestion that R&D spending fell.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/apple-dark.png">
  <img src="docs/images/apple-light.png" alt="Offline investigation with two period comparisons, the accounting bridge and a cited R&D premise check">
</picture>

[Apple's statement](https://www.sec.gov/Archives/edgar/data/320193/000032019323000077/R2.htm),
[bundled cells](src/qfin_agent/bundled/documents/aapl-2023q3.csv) and
[management passages](src/qfin_agent/bundled/documents/aapl-2023q3.json) support the
[generated example](docs/example.md). Availability is reconstructed as of the first usable instant.

## Quickstart

Install [uv](https://docs.astral.sh/uv/), then run from this checkout. Offline investigations need
no keys, network access or model downloads after installation.

```bash
uv sync --locked
uv run qfin-agent investigate --demo --mode offline
uv run qfin-agent investigate "Did Apple's operating margin decline in the quarter?" --as-of 2023-08-04T10:00:00-04:00 --mode offline --json
```

The demo prints a run ID and local report path. Open `qfin-output/index.html`. The second command
asks a single factual question. Only the statements specialist and verifier are needed after
routing. JSON goes to stdout and logs go to stderr. The original `uv run qfin-agent demo` remains
available for the filing, correction and policy walkthrough.

## A 90-second walkthrough

1. **0–25 seconds.** Run the investigation demo. Compare the three- and nine-month columns. Open
   **4 cells** to see each numerator and denominator with the exact reporting dates.
2. **25–45 seconds.** Open **8 cells** for the quarterly bridge. Gross margin as a share of sales
   rose 126.00 bps and operating expenses as a share of sales rose 96.02 bps. Subtracting the
   unrounded changes gives 29.98 bps. Over nine months the expense ratio increase was larger
   than the gross margin ratio increase.
3. **45–65 seconds.** Open the premise check. Page 18 describes rising R&D expense and higher
   headcount-related costs. The filing excerpts leave the cause of the consolidated margin
   change unresolved. Expand the timeline to see each selection and review.
4. **65–90 seconds.** Run `uv run qfin-agent evaluate-investigations --case-id segment --output qfin-output/segment`.
   In `qfin-output/segment/cases.jsonl`, compare `no_feedback` with `full.changes`. A targeted search
   replaces a Services passage with company-wide evidence. The Apple answer needed no forced dispute.

## How investigations work

```mermaid
flowchart TD
  Q["Question, issuer and as-of time"] --> S["Pin eligible filings, prices and model vintage"]
  S --> P{"Supervisor selects tasks"}
  P -->|missing scope| U["Clarify or abstain"]
  P -->|as needed| A["Statements · compare and reconcile"]
  P -->|as needed| D["Disclosures · search and inspect scope"]
  P -->|as needed| M["Market · historical close or volatility"]
  A & D & M --> R["Independent review · reopen primary evidence"]
  S -.-> R
  R -->|specific objection| C{"Supervisor · one correction round"}
  C -->|disputed claim and evidence gap| D
  C -->|withdraw or exhausted| U
  R -->|verified findings| F["Render accepted claims and remaining uncertainties"]
  U --> F
  F -->|evidence flags| B["Deterministic policy"]
  T["Analyst target, portfolio and limits"] --> B
  F & B --> O["Write-once record · CLI, API and analyst view"]
```

- [The shared service](src/qfin_agent/service.py) opens one eligible view before retrieval.
  Publication and availability must both pass. Corrections replace only the fields they restate.
  Historical questions never call current price or news feeds.
- [The graph](src/qfin_agent/investigation/workflow.py) splits supported intents, bounds concurrent
  branches and merges results in assignment order. The default limits are 24 provider attempts
  including retries, 24 tool calls including verification, concurrency 3 and a 45-second deadline.
  Adjust them with `--max-calls`, `--max-tools`, `--concurrency` and `--deadline-s`. An assignment
  requires room for verification. A failed optional branch leaves verified findings intact.
- [The specialists](src/qfin_agent/investigation/agents.py) receive their own tasks and tool
  results. Calculations use the existing Decimal functions. An explanation must match the
  requested period, issuer, metric, scope and movement. The reviewer can veto a claim. A
  disclosure objection goes back to its author for one narrower search excluding the disputed
  citation. The original, replacement or withdrawal and each verdict stay visible.
- [The policy engine](src/qfin_agent/policy.py) alone judges an analyst's proposal and handles
  reductions, review and blocks. The model has no portfolio, policy or execution tool. Records
  and the generated page contain local portfolio inputs when supplied. Keep them private.

## API and replay

Run `uv run qfin-agent serve`. The local [API contract](docs/openapi.json) includes
`POST /v1/investigations`, using the same fields as the CLI. The endpoint below creates a run.

```bash
curl -sS http://localhost:8000/v1/investigations -H 'Content-Type: application/json' \
  -d '{"question":"Did AAPL quarterly operating margin decline?","as_of":"2023-08-04T14:00:00Z","mode":"offline"}'
```

Use `GET /v1/runs/{run_id}` or `qfin-agent show RUN_ID --json` for stored playback, including
0.2 records. `qfin-agent verify RUN_ID` recomputes an offline record against its eligible inputs
and compares every field. Changing versions or the stored corpus can produce a mismatch.
`scenario RUN_ID --max-position-weight 0.25` reuses the research and creates a separate child
for a proposed weight. Timing, attempts, measured token counts and cost live in `timing.json`.
Unknown cost is null. Run IDs exclude these measurements.

### Optional model mode

Configure `OPENAI_API_KEY` and optionally `AGENT_LLM_MODEL` in the environment or a private
`.env`. Only run the following command if authorized to use the provider and incur charges.

```bash
uv run qfin-agent investigate --demo --mode model
```

Each invocation requests fresh decisions. The provider receives constrained objectives and public
evidence from the selected tools. It can select or skip work, inspect inputs, refine searches,
choose citations, object and revise. Python validates every choice. The report renders structured
findings directly. Missing credentials or failed responses produce visible rule-based fallback.
Injected test providers are labelled scripted. Use stored playback for a previous model result.

## Offline investigation results

| System | Fully supported on 22 answerable cases | Correct abstentions or clarifications on 12 unsupported cases |
|---|---:|---:|
| Current `ask` | 16 | 12 |
| Verified investigation without feedback | 19 | 12 |
| Full investigation | 22 | 12 |

The full workflow repaired three answers across two distinct source substitutions. The scorer
detected zero false assertions and zero harmful revisions. These are development fixtures with
machine-authored labels. We extended the router after inspecting misses. Live model performance
is unmeasured. See [method, costs and limitations](evals/v03/README.md) and
[case-level results](evals/v03/results/cases.jsonl).

```bash
uv run qfin-agent evaluate-investigations --check
```

## Earlier experiments and compatibility

In the separate frozen retrieval experiment on 35 held-out questions over real 10-K text, BM25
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
- **Legacy live research** keeps one bounded stance request and a separate exposure check.
  [What was wrong with the first version](docs/DEFECTS.md).

## Reproduce it in five minutes

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run qfin-agent evaluate --check
uv run python scripts/volatility.py check
uv run python scripts/volatility.py rebuild
uv run pytest -q
```

The retrieval command replays recorded embedding and reader scores and compares every published retrieval
result. The volatility commands download one 1 MB price file, check its hash, recompute the locked errors and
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
- `ask --commentary model` adds model-written text. Wording, scope, period and numeric support are checked.
- `research TICKER` reads news and prices. With `--backtest` or `--rolling` it simulates a price-only rule.

## When something goes wrong

| Problem | What happens and what to do |
|---|---|
| Prices stop arriving | The forecast becomes unavailable and names the last session. It resumes with fresh prices |
| A model version misbehaves | Run `qfin-agent models --rollback VERSION --reason "…"`. Earlier runs keep the model they used |
| A stored offline run is in doubt | `qfin-agent verify RUN_ID` recomputes it and compares every field |
| A filing was wrong | Add the correction as a new revision. Stored evidence can't be edited, and old answers stay as they were |
| A language model fails | The page says so and shows the attempts. The numbers don't depend on it |
| The output folder is damaged | Copy `qfin-output/runs` elsewhere, delete the folder and run the demo again |

## Limits

- The investigation planner supports consolidated gross and operating margins year over year,
  R&D spending direction, a stored close and five-session volatility. It can compare multiple
  spans for one fiscal endpoint. It asks for disambiguation when it cannot safely resolve a
  request. No archived news feed ships with it.
- Disclosure checks use conservative phrase and period rules. They can miss valid paraphrases,
  mixed-period sentences and indirect explanations. A verified quotation is evidence of what
  management reported. It cannot prove causality.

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
