# Separate filing check

The [first readings](first.jsonl) and [repeat readings](repeat.jsonl) were checked by a
separate model session, not by a person. Each blind session used only an empty sheet and
printed SEC filing HTML stripped of inline XBRL attributes and hidden content. The checker
and author both used GPT-6.3 Astra, so they can share mistakes. Numeric checks concern a
sample of source inputs, not all derived measures, interpretations or labels.

The author identified 1,141 distinct tuples. Four Coca-Cola standalone quarterly capex
amounts and one Dollar General final-quarter sales disclosure were excluded from sampling
because they might not appear on a primary statement. The preregistered draw from 1,136
coordinates covered 14 issuers including peers from the bundled sample. Apply the printed
scale and convert cash purchases shown as negative cash flows to the positive outlay
magnitude for comparison. There were no remaining disagreements. The records preserve
the printed signs, row labels and headings. Wording differences include Lowe's “Net earnings”
and P&G's “Accounts receivable”.

| Reading | Matches | Wilson 95% |
|---|---:|---:|
| Source amounts | 48/48 | 92.6–100% |
| Fresh repeat agreement | 12/12 | 75.8–100% |

Only after the readings were locked did the first checker receive the [leader reports](headlines.json)
and the [three available claims](../heldout/commentary_review.jsonl). Identical S4 and S5
reports were grouped by question. See [all decisions](judgments.jsonl). Ten of eleven
headlines fairly represented the table and nine answered the question. The original
H1-013 headline omitted that TXN was excluded. H1-004 identified the smaller decline
without correcting the premise that someone gained. The development revision qualifies
both cases. All three emitted claims had support, but H2-006 repeated the amount without
the requested explanation. There were too few outputs to review 30 claims. No missing
outputs were substituted. The original machine summaries describe their pre-review state.
