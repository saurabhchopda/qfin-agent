# Comparative evaluation preregistration, version 1

This protocol precedes any comparative runs. It distinguishes arithmetic on known cases,
generalization to unseen issuers, and the contribution of individual components.

## Questions and hypotheses

* Does the deterministic calculation agree with independently worked figures at displayed
  precision, preserve the public cutoff, and decline unsupported requests?
* Can new nonfinancial issuers be added through data alone? Count issuers needing a local
  concept override and list the added tags. Expect a typed refusal for financial institutions.
* On clean data expect identical numbers from S2 and S5. Measure any benefit from qualification,
  withholding and repair, including regressions. Expect few repairs. The primary comparison for
  orchestration is the paired fully supported answer rate of S5 against S3 on H-1.
* Does filtering and expanding lexical queries retrieve all required evidence? Separately test
  whether dense or reranked search adds enough to justify its overhead.

## Samples fixed in advance

| Category | D2 | H-1 |
| --- | ---: | ---: |
| Conditional ranking | 10 | 12 |
| Level comparison | 8 | 10 |
| Growth over time | 6 | 8 |
| Inventory and working capital | 6 | 6 |
| Historical replay | 6 | 8 |
| Explanation | 4 | 6 |
| Unsupported or ambiguous | 8 | 10 |

Write at least one third of each set without any registry metric label before finalizing the
glossary. Keep paraphrases, failures and difficult calendars in the denominator. D2 uses AAPL,
MSFT, GOOGL, AMZN, META, NVDA, WMT and COST. H-1 uses ADBE, CSCO, TXN, LOW, DG, KO, PG, CAT
and JPM, both together and mixed with development companies.

D1 has at least 40 hand-worked synthetic vectors. D3 injects at least 60 faults into D2, one
per run, between challenge and verification. Use five or more applicable cases per class with
a recorded seed. Change the draft or a database copy and assert the mutation took effect.
Report detection separately for wrong tag, wrong period, stale derived quarter, mismatched
vintages, sign, scale by 1,000, future availability, swapped ranking, bridge row, headline
number, quote scope and quote period. Retain classes with zero detections.

D4 uses the 35 published questions and at least 40 new model-labelled line-item questions on
the inspected 2018–2020 corpus. H-2 uses at least 60 new line-item questions on filings
ingested after the first seal. Report each split independently. D1–D4 are development data.

## Two-step freeze

1. **Before acquiring any held-out data**, commit the protocol, H-1 questions, sampling rules,
   code and configuration. Commit a manifest identifying the clean code revision and SHA-256
   hashes of questions, concept map, glossary, metric versions and executable inputs. Until
   this seal, do not ingest, view, query or plot held-out data. Names alone are allowed.
2. With the first seal fixed, acquire and hash inputs, record local tag additions separately,
   write H-2 questions and prepare both answer keys independently. **Before running any system**
   commit the completed `heldout/manifest.json` with the first seal, input and override hashes,
   SHA-256 hashes of both question sets and labels, and the frozen code revision. No tuning
   between seals. Refuse a dirty tree, an incomplete seal, a code change or any hash mismatch.

Run held-out systems once. Log every attempt in RUNS.md with commit and reason. Preserve and
report the first outcome and any corrected rerun, including label changes, their causes and
both scores. After exposure mark the set development data. No reclassification of failures.

## Independence and checks

Join questions and labels by ID only after all systems finish. Keep keys and worksheets out of
prompts and tool inputs. D1 origin is `hand_worked_synthetic`. D2 uses
`implementer_from_sec_values`. Each worksheet lists explicit accession, us-gaap tag, USD
value, start (empty for instants), end and arithmetic. The standalone calculator looks up
author-selected tuples in raw companyfacts and has no period, vintage or tag selection rules.
No product output supplies a label.

For H-1 stratify 48 distinct numeric source cells by issuer and measure, cycling through
issuers in sorted order. At each turn choose the least represented available measure
(alphabetical tie break) and the first unused cell by accession, statement, line and period. Use every fourth selected cell for a second
fresh session (12 repeats). Supply only the blank review CSV and SEC filing HTML to a fresh
GPT-6.3 Astra session that wrote neither engine, verifier nor labels. Read printed statements,
record statement name, row, column heading and number without inline XBRL, companyfacts,
worksheets, keys, code or outputs. Lock the readings before showing reports. Have the checker
assess every H-1 leader headline against its table and 30 H-2 claims (in case order, one per
case then cycle if needed) for scope, period and support. Reopen filings for disagreements,
log every cause and report repeat consistency. Use `origin=model_from_filing` and
`checked_by="separate GPT-6.3 Astra session"`. Reserve `human_from_filing` for actual human
checks, separately dated by role. Report "checked by a separate model session, not by a person"
and the risk of correlated mistakes from using the same model. Until then state "labels
prepared by the implementing model, not independently checked".

## Systems and fairness

Rotate order by case. Give systems identical questions, cutoff, database and limits (16 model
calls, 48 tools, 60 seconds, concurrency 3). S1 is v0.3 investigate. S2 plans, computes and
ranks deterministically without challenge, commentary or verification. S3 uses one model loop
with the same tools and budget. S4 runs the full graph without feedback. S5 permits verification
and one correction. Run S1, S2, S4 and S5 offline. Mark unrun systems explicitly. Scripted
providers do not count as model evidence.

Report S1 on comparative questions (expected clarification) beside a shared test of at least
12 single-company margin year-over-year questions. Give S1 documents parsed from the saved
SEC responses and score S2–S5 on the corresponding issuer's yoy cell in a paired comparison.
Stratify Walmart separately because net sales and total revenue can differ.

For live runs record dated provider prices and estimates first. Make one small call, then
stratify 12 D2 cases for S3 and S5 and reassess costs before extending. Prioritize paired H-1
S3/S5, then S4. Log tokens, attempts and estimates after each batch. Stop before exceeding
USD 4 estimated spend within USD 5 total. Without prices report money as null. Fewer than
60 paired cases are exploratory. Without S3 the benefit of several agents is unmeasured.

## Scoring and decisions

A supported case requires correct status, interpretation, every displayed figure, stated
definition, required qualifications, resolving evidence and no unsupported claim. Count
crashes as failures. Match cells by issuer, metric, basis, period and unit, then round Decimal
half up (percent and multiples to two places, basis points and USD billions to one). Require
the correct gap for unavailable values. Count unsupported substitutions even when labelled
as estimates. Report denominators, including zero coverage, and all adverse outcomes.

* Track exact issuer set, metrics, windows and conditions, correct published values, coverage
  of labelled cells, formula/unit/sign errors, period selection, rank, leader and identity closure.
* Track lineage to filing, citation resolution, future evidence, correct abstention, unsupported
  claims per 100, missed and false qualifications, successful and harmful repairs, withdrawals,
  clean false alarms and detection by class.
* Report valid tool and agent choices, correct line selection, ablation deltas, attempts, retries,
  tokens, tool counts, peak memory, raw-response cache hits/requests and node and total p50/p95
  latency. Time 30 warm runs per type after one warm-up at concurrency one and two.
* Compare published BM25, successive scope filtering, glossary expansion and per-line queries,
  then dense fusion and top-20 reranking against the resulting lexical method. Report recall
  at 5 and 20, precision at 5, nDCG at 10, MRR, all-required recall at 5, reconciled quotes,
  median and p95 search time and indexing time. Report losses and remove losing lexical steps.

Report Wilson 95% intervals on proportions, including the blind check. Cluster repeated
variants together (all must pass), show cluster counts and use exact two-sided McNemar
tests on paired cluster outcomes. No significance claims on development sets. Require at
least 60 paired questions and p < 0.05 for S5 over offline S5 to justify a future model
default, or S5 over S3 to justify multiple agents. Otherwise favor a single agent for the
next version. Keep offline default here. Dense or rerank requires the same sample and test
on all-required recall at 5, no category losing more than two questions and median under
100 ms. Keep correction on by default only with a successful D2 or D3 repair and no harmful
revision. Require at least one correct challenger qualification and at most 10% false
qualifications on cases without a required qualification.

## Release gates

| Gate | Requirement |
| --- | --- |
| G1 | Existing suites reproduce with only approved compatibility edits. |
| G2 | Every D1 and D2 published value correct at display precision. |
| G3 | Zero future facts or passages, including at least 200 random cutoffs. |
| G4 | Every number resolves to a filing via lineage. |
| G5 | Zero fabricated or substituted unsupported metrics. |
| G6 | Detect every seeded fault in claimed classes with zero clean D2 false alarms. |
| G7 | Budgets hold with slow, failing and hostile providers across two to five issuers. |
| G8 | All five scenarios pass CLI, API and browser offline in a read-only, networkless container. |
| G9 | Warm offline three-company p95 at concurrency one at most two seconds, excluding interpreter startup. |
| G10 | H-1 run and reported with intervals. Investigate, fix and disclose every wrong published value. |
| G11 | H-2 and separate model check reported with limitations above. |

G1–G9 block release. G10–G11 are required for the preferred release. Without G10 make no
generalization claim. Below 80% H-1 cell coverage, warn that new companies may need concept
review and give the count. Commentary stays experimental without G11. Freeze a versioned
summary and case records for exact offline reproduction, separate from timing measurements.
