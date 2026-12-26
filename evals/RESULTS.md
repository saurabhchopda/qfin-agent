# Retrieval experiment results

Protocol: [PROTOCOL.md](PROTOCOL.md). Every number below comes from
[results/summary.json](results/summary.json) and [results/cases.jsonl](results/cases.jsonl), which
`uv run qfin-agent evaluate --check` reproduces offline from recorded model outputs.

## Finding

**Hybrid retrieval did not help, so the analyst workflow keeps BM25.** On 35 held-out questions
hybrid gave 7 fully supported answers and lexical gave 10. They disagreed on 7 questions, 5 to 2 in
favour of lexical (exact p = 0.45). That is too little evidence to call lexical better. It does show
no reason to add an embedding model.

| Retrieval, `graph` answerer | Fully supported | All evidence in top 5 | Unsupported quotations | Correct abstentions | Median retrieval |
|---|---:|---:|---:|---:|---:|
| Lexical | 10/35 | 16/35 | 15/34 | 7/10 | 0.8 ms |
| Dense | 9/35 | 14/35 | 21/38 | 7/10 | 17.2 ms |
| Hybrid | 7/35 | 14/35 | 23/38 | 7/10 | 18.2 ms |

With passages filtered to the fiscal years in the question, all three reach 11/35.

**Checking each quotation helped more than changing retrieval.** On identical lexical evidence the
`graph` answerer gave 10 supported answers and `simple` gave 3, with no question lost (exact p =
0.016). It also answered more questions it should have refused: 3 of 10, against 1 of 10. The two
answerers use thresholds tuned separately on development questions, so this compares two tuned
systems, not the graph structure alone.

**Neither system is good enough to answer unattended.** Lexical with `graph` fully supported 29% of
answers. By question style: 8/14 with the filing's own wording, 1/14 paraphrased, 1/7 in two parts.

## A failure worth reading

> Why did Walmart's operating expenses as a percentage of net sales decrease in fiscal 2020?

Lexical retrieval returned four passages about Sam's Club and Walmart International and one about
fiscal 2018. The system then quoted `WMT-FY2020#047`:

> The decrease in operating expenses as a percentage of *segment* net sales for fiscal 2020 was
> primarily due to positive comparable sales in the majority of our markets and cost discipline
> across multiple markets...

The quotation is real, the year is right and the citation resolves. It still explains the
International segment, not the company. BM25 prefers those passages because each segment repeats the
phrase. Hybrid ranked the consolidated passage first and answered correctly.

The reverse also happens. For Microsoft's fiscal 2020 gross margin percentage, BM25 found the
company-level sentence and hybrid returned five passages without it.

In 19 of the 25 lexical misses the system returned a genuine quotation that did not answer the
question. This is why the analyst view labels the scope of each passage and only claims a cause when
the passage is about the consolidated figure.

## Other slices

| Slice | Result | Note |
|---|---:|---|
| Structured arithmetic, real SEC facts | 12/12 | 11/12 on the first run, see below |
| Awkward evidence, fictional issuers | 8/8 | Revisions, duplicate, conflict, stale, embedded instructions, units, missing data |
| Language-model answerer | Unrun | No model was called. Its validation is tested with an injected provider |

The first held-out run scored 11/12 on arithmetic. The service looked up fiscal periods through
operating income, and NIKE does not report that line, so a gross-margin question was refused. The
service was fixed and the slice rerun. That one case is therefore no longer a held-out result. The
retrieval results are from the single scoring run and did not change.

## Limits

- A language model wrote the questions and answer key. Code checked them; no person has reviewed them.
- 35 questions from 7 companies can only detect large differences.
- The scorer accepts any sentence from a passage that supports a required point, and rejects a
  correct sentence from a passage the key does not list.
- The models are small and general-purpose. A stronger embedding model or reader could change the
  result, and so could tables, which the source text lacks.

## What would change the decision

Hybrid would be adopted if it won on a larger, human-reviewed set at the same evidence budget, most
likely one dominated by paraphrased questions. The paraphrase slice is where every method fails now.
