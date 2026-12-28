# Comparative evaluation

The [protocol](PROTOCOL.md) was committed before scoring. The [development summary](results/summary.json)
and [case records](results/cases.jsonl) use fixed labels and deterministic scoring. The CLI
replays S1, S2, S4 and S5 and [fault injection](results/faults.json) with
`uv run qfin-agent evaluate-comparisons --check`. Run the separate
[retrieval check](retrieval/README.md) with `uv run python -m qfin_agent.evals.retrieval_v04 --check`.
[Timings](results/latency.json) are machine-specific. Live system S3 and paid model variants
were not run. No live tool-selection accuracy or multi-agent benefit can be inferred.

## What changed on new issuers

The [run log](RUNS.md) identifies every attempt. The [code seal](heldout/code.json) came
before source acquisition. The [input seal](heldout/manifest.json) came after acquisition
and independent key preparation, before system scoring. The guard requires the registered
revision, a clean tree and the exact archived workspace. Full SEC HTML and the SQLite
database stay outside this repository. A fresh download cannot reproduce their byte hashes.
The numeric and commentary cohorts are now development data.

| System | First supported | Wilson 95% | After local extension |
|---|---:|---:|---:|
| S1 investigation | 0/60 | 0.0–6.0% | 0/60 |
| S2 deterministic | 14/60 | 14.4–35.4% | 14/60 |
| S3 single model | Unrun | — | Unrun |
| S4 verified | 33/60 | 42.5–66.9% | 34/60 |
| S5 with feedback | 33/60 | 42.5–66.9% | 34/60 |

See the [first summary](results/heldout/summary.json), [case errors](results/heldout/cases.jsonl),
[local extension](results/adapted/summary.json) and [headline replay](results/headlines/summary.json).
Only the first run estimates performance on unseen issuers. At displayed precision the default
system matched all 514 returned keyed cells of 632 expected. It matched 34 of 35 returned
keyed bridge figures out of 46 expected. In H1-045 an unmapped Adobe R&D line was absorbed
in the residual. After checking the printed income statement, the separate development
workspace added [one tag](heldout/adobe.local.json) and replayed Adobe from raw data.
The resulting 36 returned bridge figures all matched. One of nine new issuers needed
this local change. H1-048 reports the reverse company order from its worksheet. The signed
differences reverse accordingly and remain scored as a miss. Fiscal-year alignment,
unrecognized questions and strict positive-change screens also cost supported cases.
The post-review wording change did not change the scored cases.

The [commentary results](results/heldout/commentary_summary.json) show complete evidence
in five passages for 31, 43, 50 and 42 of 64 questions under R0 through R3 respectively.
Only one numeric claim reconciled. Two claims were directional, 30 were withdrawn and
31 had no claim. Read the [separate model check](results/review/README.md) for blind
reading methods, headline errors and the 27-claim shortfall. Commentary is experimental.

## Files and conventions

* [D1](dev/vectors.json) contains hand-worked synthetic examples. Each metric input list
  contains quarterly USD amounts from oldest to newest. Inventory for turnover includes the
  opening balance. Other balance sheet inputs are closing scalars. `weeks` gives successive
  quarter lengths. An omitted input has no reported observations. A null inside a list is a
  missing point. Load `superseded` first at an earlier filing time for the same dates.
  Subtraction vectors use pairs of publication order and USD amount. Ranking vectors maximize
  the basis-point change among qualifying issuers.
* [D2 questions](dev/questions.jsonl) and [labels](dev/labels.jsonl) join on `id`. A window
  gives the selected end date and number of quarters. In a label, `values` contains cells
  with their worksheet row names. Decimal strings preserve the arithmetic before display
  rounding. Compare at displayed precision per the protocol. Tolerances are half a displayed
  increment in native units. A forbidden metric may be offered as an alternative in prose
  but must have no published value. A refusal has a rationale and no financial operands.
* [Shared questions](shared/questions.jsonl) pair a direct S1 question with a two-company
  comparison. Score only the named issuer's year-over-year margin change. In the
  [shared key](shared/labels.jsonl), `s1_values` applies to investigate and `values` to
  comparison systems. Report the net-sales stratum separately.
* [Reference cells](dev/reference.json) cover the eight development issuers independently
  of the question mix. The single-issuer bridges compare trailing windows. The retail bridge
  subtracts Costco from Walmart. Contributions use unrounded shares, so tiny residuals can
  arise at Decimal precision 40. The `diagnostics` list keeps a raw turnover calculation
  separate from a required materiality gap. [Vintage examples](dev/vintages.json) include
  selected long and short accessions, end-of-day UTC cutoffs and rejected alternatives.
* [H-1](heldout/questions.jsonl) has [worksheet labels](heldout/labels.jsonl) and [filing identifiers](heldout/sources.json).

The implementing model selected development SEC coordinates and wrote the arithmetic.
Development keys have no independent filing check. The [development source list](dev/sources.json) identifies
the saved SEC responses by URL, retrieval instant and SHA-256 of the decompressed bytes.
Submissions identify the filing times. Companyfacts contributes the numerical operands.
For trailing windows use the reported quarters where available, since rounding in the
year-to-date amounts can affect a displayed result. A final quarter without a direct amount
uses the annual figure less its matching interim amount.

Conditional rankings first screen on the full-window condition. The omission test keeps that
group fixed and recomputes the objective after dropping each matched quarter pair. The
worksheets also show a fresh condition screen for each omission, recorded separately as
`retested_condition_leaders`. A single reversal adds a note. Two or more reversals, or
a different endpoint leader, qualify the ranking. A leading change can still be negative.

## Replaying a worksheet

Supply the directory of saved `cf_SYMBOL.json.gz` or plain `cf_SYMBOL.json` files. From the
repository root, run the following with the directory in `SEC_RAW`.

```sh
python scripts/label_worksheet.py "$SEC_RAW" evals/v04/{dev,shared}/worksheets/*.md
```

Each `USD` row fixes the issuer, accession, us-gaap tag, start and end. An instant has a
blank start. A `calc` row names earlier rows in an expression containing integers,
parentheses and basic arithmetic. The script prints the computed rows as JSON lines and
rejects missing or conflicting facts and disagreements with recorded figures. A blank result
lets the author calculate a new row. The script does no calendar alignment or tag selection.

## Preparing a blind review

After the first seal, prepare a coordinate CSV with fields `issuer`, `metric`, `accession`,
`statement_name`, `line_label` and `period` (the printed column heading). Keep the input
private to the person or process drawing the sample. Use the same candidate file for both
draws. Duplicate statement cells count once, even if they feed several metrics.

```sh
python scripts/review_sheet.py candidates.csv > review.csv
python scripts/review_sheet.py candidates.csv --repeat > repeat.csv
```

Only the four filing coordinates and an empty value column go to each fresh checker with
the relevant filing HTML. The separate sessions receive different sheets. Record any
discrepancies and follow the protocol for checking headlines and commentary after locking
the numeric readings.
