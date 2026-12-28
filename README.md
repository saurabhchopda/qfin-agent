# QFin Agent 0.4.0

**Which company improved operating margin the most while increasing capital expenditure?**

For Microsoft, Alphabet and Meta, the answer depends on how you measure improvement.
Compare the latest four reported quarters with the preceding four and Alphabet leads
(GOOGL +113.3 bps, MSFT +83.8 bps). Compare the first and last quarters alone and
Microsoft leads. Removing either the second or third matching quarter pair also changes
the winner. Meta's operating margin fell, so it misses the screen.

[Read the generated report](docs/comparison-example.md) for the period ends, bridge,
challenges and SEC accessions. The snapshot is a historical example. The ranking makes
no claim about investment returns.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/comparison-dark.png">
  <img src="docs/images/comparison-light.png" alt="Comparative workspace showing the eligibility screen, ranking and reasons the lead changes">
</picture>

## Try it offline

After installing [uv](https://docs.astral.sh/uv/) and syncing dependencies, the demo and
workspace need no API key, network or model download.

```sh
uv sync --locked
uv run qfin-agent compare --demo
uv run qfin-agent serve
```

Open <http://localhost:8000>. Choose an example or ask about two to five companies.
Open a value to trace the formula to its filing. The library reopens previous comparisons.
The demo runs the three-company screen, the retail comparison, historical replay and an
unsupported question. Its first report also opens offline in `qfin-output/comparison.html`.

```sh
uv run qfin-agent issuers
uv run qfin-agent coverage WMT
uv run qfin-agent compare "Apple or Microsoft: who shows stronger operating efficiency? What evidence speaks against that assessment?" --as-of 2026-12-27
uv run qfin-agent compare "Who earned the best return on AI infrastructure investments, Microsoft, Alphabet or Meta?"
```

The last question is declined. Cash spent on property and equipment does not isolate
returns from AI investments. The [14 measures](docs/METRICS.md) cover consolidated USD
statements. Financial institutions, segment returns and causal attribution are outside
the comparison template. The bundled snapshot covers AAPL, AMZN, COST, GOOGL, META,
MSFT, NVDA and WMT. It includes numbers only for these comparisons.

## Use and audit a comparison

```sh
curl -sS http://localhost:8000/v1/comparisons -H 'Content-Type: application/json' \
  -d '{"question":"Compare Walmart and Costco on gross margin and inventory turnover.","as_of":"2026-12-27T00:00:00Z"}'
```

Fetch a saved record with `GET /v1/comparisons/{comparison_id}`. Append `/report.md` or
`/report.html` to export it. Use `qfin-agent show ID --json` for playback and
`qfin-agent verify ID` to recompute a compatible offline record at its original ingest
watermark. See [API](docs/openapi.json), [architecture](docs/ARCHITECTURE.md) and
[data and calendars](docs/DATA.md). The unauthenticated server is for local use.

Commentary is experimental. To add management disclosures, configure the SEC contact
privately and run `uv run qfin-agent ingest --issuer MSFT --issuer GOOGL --issuer META --commentary`.
In the [flagship disclosure test](evals/v04/results/flagship.json), the default run retained
no explanation. Opting in to `--feedback` recovered one Microsoft cost-of-revenue quote.
It does not explain the whole comparison. Full filing text stays in the local workspace.

## What the evaluation found

| System | Development | Shared margin | Held out |
|---|---:|---:|---:|
| S1 | 0/48 | 8/12 | 0/60 |
| S2 | 20/48 | 12/12 | 14/60 |
| S3 | Not run | Not run | Not run |
| S4 | 34/48 | 12/12 | 33/60 |
| S5 | 34/48 | 12/12 | 33/60 |

Cells count fully supported cases. S1 is the earlier single-company investigation.
The shared test scores the same issuer's year-over-year change, with a peer added for
comparisons. S2 computes and ranks without challenge or verification. S3 is a single model
loop. S4 is the default offline graph and S5 permits a correction. No live model runs were
made because the designated key file was absent. Scripted tests cannot show a multi-agent
advantage. Favor a single agent for the next version until a paired comparison supports
the added complexity.

- [Development](evals/v04/results/summary.json), S4 — 531/542 keyed cells returned,
  531/531 returned cells correct at displayed precision, 72/72 keyed bridge values correct,
  23/25 required disclosures and 0/15 false qualifications. Other cells received arithmetic
  and lineage checks. Interpretation still failed on conditions and ranking. A strict
  positive-improvement screen can exclude the smallest decline. Calendar alignment excluded
  a peer in two cases. The scorer also expected an instant basis for two current ratios.
- [Fault injection](evals/v04/results/faults.json) detected 60/60 injected faults with
  no false alarms on 40 clean numeric drafts. There were 10 repairs, 50 withdrawals and 1 harmful revision.
  Removing a bad quarter also lost a sensitivity check. Feedback is off by default.
- [Latency](evals/v04/results/latency.json) for the flagship service call at concurrency one
  reached a 95th percentile of 373 ms over 30 warm runs on the test machine. This excludes
  interpreter startup. [Retrieval experiments](evals/v04/retrieval/README.md) found losses from
  glossary expansion and query splitting. Dense retrieval and reranking were not run for the
  comparison study because offline scores were unavailable.

On the [first held-out run](evals/v04/results/heldout/summary.json), S4 supported 33/60
cases (95% Wilson interval 42.5%–66.9%). It returned 514/632 keyed cells and all
514 matched. Of 35 returned keyed bridge figures, 34 matched. The remaining residual
included Adobe R&D because its tag was missing. After checking the statement, adding
one local tag brought the [development rerun](evals/v04/RUNS.md) to 36/36 bridge figures
and 34/60 supported cases. Inspect the concept map for new companies.

Later reviews changed how questions are read and what the verifier checks. The held-out
study was not rerun, so its scores describe the earlier code. Ambiguous questions now ask
for clarification, but unusual wording can still be misread. Check the reading shown with
each answer.

The [blind sample](evals/v04/results/review/first.jsonl) matched 48/48 printed values
(95% Wilson interval 92.6%–100%). An additional fresh session agreed on 12/12 repeats.
These readings were checked by a separate model session, not by a person. Both the
implementer and checker used GPT-6.3 Astra and can share mistakes. The check also found
two headlines that needed to acknowledge a decline or an excluded company. Both now
qualify the comparison. This check does not validate every answer key or assumption.

The [commentary study](evals/v04/results/heldout/commentary_summary.json) yielded only
three claims from 64 questions. One reconciled with a numeric disclosure and two were
directional. All three had textual support, but only two answered the question.
The 30-claim review target was missed. Treat commentary as experimental.

See the [protocol and results](evals/v04/README.md) for error counts, intervals and limitations.

```sh
uv run qfin-agent evaluate-comparisons --check
uv run python -m qfin_agent.evals.retrieval_v04 --check
docker build -t qfin-agent .
docker run --rm --network none --read-only --tmpfs /data:uid=10001 --cap-drop ALL qfin-agent compare --demo
```

## Single-company investigations

Run `uv run qfin-agent investigate --demo` and visit the [archive](http://localhost:8000/archive).
The [Apple example](docs/example.md) separates the quarter from the nine-month result and
checks management's R&D explanation. Existing investigation, forecast, scenario and replay
commands remain available. Earlier records keep their original identifiers. Use `show`
for playback. Running `verify` on a 0.2 or 0.3 record reports a difference because the
recomputed record includes the current code version.

## Earlier experiments and compatibility

In the separate frozen retrieval experiment on 35 held-out questions over real 10-K text, BM25
keyword search gave 10 fully supported answers. Adding embeddings gave 7. The gap is small enough to
be chance (p = 0.45), so it is no proof that BM25 is better, but it is no reason to add an embedding
model either. [Results](evals/RESULTS.md).

## What the original demo shows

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

## Reproduce the earlier studies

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

`serve` puts the earlier page on <http://localhost:8000/archive> and the API under `/v1/runs`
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
| The output folder is damaged | Back up the entire workspace. Start a separate one with `--workspace` |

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
