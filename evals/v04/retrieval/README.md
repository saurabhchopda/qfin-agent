# D4 development retrieval

Fiscal-year filtering found complete evidence for five additional questions on each split
without losing a question. Glossary expansion lost three published cases and gained one new case.
Splitting the expanded query helped multipart requests overall but also lost a case.
**Only filtering improved both splits without any regression.** Under the loss rule, retain
filtering and leave blanket expansion and splitting out of the default pending further tests.
This experiment makes no product changes.

## Complete evidence in five passages

| Development sample | Questions | R0 | R1 | R2 | R3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published | 35 | 16 | 21 | 18 | 21 |
| Filing terms | 14 | 12 | 14 | 13 | 13 |
| Paraphrase | 14 | 2 | 3 | 3 | 3 |
| Two parts | 7 | 2 | 4 | 2 | 5 |
| New line items | 47 | 23 | 28 | 29 | 32 |
| Filing terms | 19 | 16 | 19 | 19 | 19 |
| Paraphrase | 18 | 3 | 5 | 5 | 5 |
| Two parts | 10 | 4 | 4 | 5 | 8 |

R2 moved the best evidence for Microsoft's 2019 sales and marketing costs (`msft-2`)
from third to fourteenth. R3 recovered `cost-5` and `sbux-5`, gained `nke-5` and four new cases but pushed Amazon's
operating cash flow explanation (`d4-039`) from third to sixth. Even after decomposition,
only 5 of 18 new paraphrases had complete evidence. These are development observations.
They provide no estimate of generalization or answer accuracy.

[Results](results.json) include every win and loss by ID, paired exact two-sided McNemar
tests, Wilson 95% intervals, denominators and metrics by style. Each question is its own
cluster. There are no repeated prompt variants. [Case records](cases.jsonl) retain the
ordered top 20 and the full-ranking position of the first match for each required point.
[Timings](timings.json) are machine-specific and excluded from deterministic comparisons.

## Design and limits

The [preregistration](../PROTOCOL.md) treats both samples as development data. The
[published study](../../PROTOCOL.md) supplies the 35 text questions from its former test
split, including the original alternative passages and accepted documents. All inputs use
the same archived 2018–2020 Item 7 corpus. It contains 10-Ks only, so form filtering has
no independent effect. New [questions](questions.jsonl) cover all ten issuers, including
multi-year and cross-company requests. Their [labels](labels.jsonl) were fixed before
ranking, with each point tied to a source accession, exact excerpt and accepted passage IDs
in the requested year's filing. These are labels prepared by the implementing model, not
independently checked. The scorer validates the excerpts and provenance after all rankings
exist. The original study's model labels also lack human review.

* R0 uses the published body-only BM25 (`k1=1.2`, `b=0.75`) on named issuers available by
  the cutoff. R1 limits that pool to fiscal years in the question before fitting BM25.
  Each replay checks both arms against all 35 saved ordered top fives and completeness flags.
* R2 adds the registry phrases for each matched line or metric and the movement terms
  “increased decreased driven by primarily due to”. Unmatched questions stay unchanged.
* R3 splits by the study's question clauses, inheriting an omitted year or issuer and
  carrying forward glossary terms for elliptical follow-ups. Each clause gets its own
  eligible pool and expanded query. Interleave results in clause order, skipping duplicate
  IDs, with one shared five-passage budget. These are ranking ablations before product
  quote selection, diversification or verification.
* Recall pools required points, allowing any accepted passage per point. Complete recall
  requires every point in five. Precision uses relevant passage slots divided by five per
  question, including empty slots. Binary nDCG@10 uses all accepted passages for ideal gain.
  MRR uses the first relevant positive match at any rank. Missing hits receive zero.
  Point and slot intervals are descriptive because observations within a question can depend
  on one another.
* Reconciled-quote rate is unavailable (`null`). The corpus has no matching financial
  panels for checking scope, period and amounts. R4 could replay all distinct passage
  bodies, but 28 of 42 published and 57 of 57 new R3 query strings lack recorded vectors.
  R5 lacks top-20 passage reranker scores. Neither ran.

## Offline reproduction

From the repository root with dependencies installed, run

```sh
uv run --offline python -m qfin_agent.evals.retrieval_v04 --check
uv run --offline pytest -q tests/evals/test_retrieval_v04.py
```

Omit `--check` to regenerate results and case records. Use `--timings` separately to
replace the local timing sample. Index time covers building the distinct eligible pools
once per system and split. After one warm-up, measure 30 searches per question and system
at one and two worker threads, rotating system order by question. Wall times include
routing, query construction, ranking and merging, excluding queueing and scoring. The
report gives median and nearest-rank p95 in milliseconds.
