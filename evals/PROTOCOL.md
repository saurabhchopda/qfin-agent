# Retrieval experiment protocol

Written and committed before any retrieval method was run on this corpus.

**Question.** Does hybrid retrieval increase the fraction of fully supported answers over lexical
retrieval when every method may pass five passages to the same answerer?

## Data

- 1,470 passages from the Item 7 text of 20 real 10-K filings, two adjacent fiscal years for each of
  10 issuers. Source and hashes: `filings.json`. Tables are absent from the source text.
- Split by issuer. Development: Apple, Target, Amazon. Held out: Costco, Walmart, Home Depot,
  General Mills, Microsoft, Starbucks, Nike. Adjacent filings from one company repeat sentences, so
  one company never appears on both sides.
- Both years stay eligible. The neighbouring year is a deliberate near miss.
- Questions (`questions.json`) and the answer key (`labels.json`) are separate files. The scorer
  opens the key only after every answer has been produced.
- A language model wrote the questions and key from the filings. Code checked that every key phrase
  exists in an accepted filing. **No person has reviewed them.**

| Slice | Dev | Held out | Scored for |
|---|---:|---:|---|
| Text questions | 15 | 35 | Primary comparison |
| Unanswerable | 4 | 10 | Correct abstention |
| Structured arithmetic (real SEC facts) | 2 | 12 | Exactness, reported apart |
| Awkward evidence (fictional issuers) | 1 | 8 | Service behavior, reported apart |

Held-out text questions: 14 use the filing's wording, 14 paraphrase it, 7 have two parts.

## Methods

Eligibility (issuer, then availability at the as-of time) is applied before ranking.

- `lexical`: BM25, k1 = 1.2, b = 0.75.
- `dense`: cosine similarity of all-MiniLM-L6-v2 embeddings.
- `hybrid`: reciprocal rank fusion of the two, k = 60.

Two answerers read the same five passages. Both use one cross-encoder (ms-marco-MiniLM-L6-v2) to
score sentences, and both can only quote.

- `simple`: the best-scoring sentences for the whole question.
- `graph`: split the question, check the fiscal year of each quotation, abstain if any part fails.

A language-model answerer exists in code. It is reported as unrun unless a run is recorded.

## Measures

An answer is **fully supported** when it quotes every required point from an accepted filing and every
quotation comes from a passage that supports a required point. Abstaining on an answerable question
is a miss.

- **Primary:** fully supported fraction on the 35 held-out text questions, `hybrid` against
  `lexical`, answered by `graph`. Exact two-sided McNemar test on paired outcomes.
- **Second comparison:** `graph` against `simple` on identical `lexical` evidence.
- Also reported: all required evidence in the top five, unsupported quotations, correct abstentions,
  results by question style, and latency.
- **Predeclared ablation:** the same comparison after filtering passages to the fiscal years named in
  the question.

Each miss gets the first failing stage: routing, retrieval, extraction or generation. Structured cases
can also fail on arithmetic.

## Tuning

Development questions only. Choices: indexed text (body, or heading plus body), reader threshold per
answerer, and number of quotations for `simple`. The objective is correct outcomes on the 19
development questions averaged over the three retrieval methods, so no method is favoured. Ties go to
the higher threshold and fewer quotations. BM25 and fusion constants are not tuned.

The held-out set is scored once with the chosen settings. Later label corrections, if any, will be
listed in the results with both scores.

## Decision rule

Keep lexical retrieval unless hybrid is better on the primary measure by more than chance would
explain (p < 0.05). With 35 pairs only large differences can be detected, so a null result means
"not shown", not "equal".
