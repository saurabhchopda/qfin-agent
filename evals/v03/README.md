# Investigation regression study

The [34 requests](questions.json) use the bundled Apple and Larkfield data and
[two fictional issuers](filings.json). These are engineering regression cases. Codex wrote the
[labels](labels.json) from the source data and there was no independent human review. A 33-case
pilot exposed two missed causal phrasings. We extended the intent rules and added the quarter plus
year-to-date case during development. These results measure behavior on the resulting fixtures.
They give no estimate of live model accuracy or generalization.

## Reproduce offline

From the repository root, run the following commands.

```bash
uv run qfin-agent evaluate-investigations --check
uv run qfin-agent evaluate-investigations --case-id segment --output qfin-output/segment
```

The first command compares [the summary](results/summary.json) and [each outcome](results/cases.jsonl)
exactly. Timings are measured separately and vary by machine. The second writes the three observations
for one fictional company. Inspect `full.changes` to see the original and replacement evidence IDs.

| Offline system | Fully supported | Correct abstention or clarification | Detected false assertions | Agent calls | Tool calls | Median ms |
|---|---:|---:|---:|---:|---:|---:|
| Current `ask` | 16/22 | 12/12 | 0 | 0 | 0 | 1.361 |
| Investigation with verification, feedback disabled | 19/22 | 12/12 | 0 | 131 | 97 | 9.274 |
| Investigation with one correction round available | 22/22 | 12/12 | 0 | 140 | 103 | 10.002 |

The reviewer enabled three repairs and no harmful revisions were observed. The three repairs cover
two distinct evidence substitutions. Both `segment` and `freight` replace the same Services passage
with Nordpine's company-wide operating margin disclosure. The other repair replaces the gross margin
passage. These cases are correlated. The baseline already found the company-wide cause in those
cases. The full workflow's gains over the baseline came from handling multiple periods, testing a
spending premise and including a requested historical close.

## Protocol and limits

- Each system receives the same question, eligible corpus, cutoff, portfolio and limits. Run order
  rotates. Each investigation has 24 tool calls, 24 provider attempts, concurrency 3 and 45 seconds.
  The deterministic baseline runs directly, without graph dispatches. Its zero counts exclude ordinary
  internal functions such as its calculator and retriever.
- Agent counts sum supervisor passes, specialist assignments and independent claim reviews. Tool
  counts include reopening evidence. None of these offline dispatches invokes a language model.
  [Latency](results/latency.json) is one service execution per case including graph construction,
  excluding interface rendering. No statistical significance is claimed.
- The scorer reads the key after the runs. It checks required answer components, cited cells, reported
  precision and units, period, scope, policy and selected passages. A partial answer misses the whole
  case. Unsupported cases are scored separately. False assertions count detected mismatches, not every
  possible misreading of open-ended prose. A repair requires both a paired gain and a verified change
  of evidence. A harmful revision is a paired loss with a revision.
- The [integration tests](../../tests/e2e/test_investigate.py) and
  [wording regressions](../../tests/regression/test_grounding.py) additionally exercise inverted signs,
  conflicting or injected text, unit errors, unavailable providers, retries, concurrency, deadlines,
  fabricated IDs, prohibited actions and policy isolation. They contribute no extra points to the table.
- The original [35-question retrieval study](../RESULTS.md) remains separate and uses its original
  protocol identifiers and recorded model scores.

## Optional model evaluation

With an authorized provider key, `uv run qfin-agent evaluate-investigations --mode model --case-id segment --output qfin-output/model-segment`
requests fresh inference. It may incur charges for up to 48 attempts across two graph variants.
Omitting the case filter allows up to 1,632 attempts across the suite. The baseline remains
deterministic. Inspect execution modes and fallback counts before interpreting a result. The two
variants make independent calls, so differences can include sampling variation. No live evaluation
is included here. The reference files are reserved for complete offline runs.
