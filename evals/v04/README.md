# Comparative evaluation fixtures

[Protocol](PROTOCOL.md) records the hypotheses and decision rules. These are development
fixtures and preregistered prompts. No systems have been scored here. The benefit of several
agents over one is unmeasured. Commentary remains experimental.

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
* [H-1](heldout/questions.jsonl) contains prompts only. Its presence does not constitute
  either freeze. See the protocol before acquiring any data.

The implementing model selected SEC coordinates and wrote the arithmetic. No independent
filing check has been performed. The [development source list](dev/sources.json) identifies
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
