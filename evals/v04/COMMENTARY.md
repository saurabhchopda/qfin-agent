# H-2 offline commentary study

Follow the [two-step freeze](PROTOCOL.md). Only after seal one, choose at least 60 new
single-filing line questions from newly ingested periodic filings. Read the source and
stored MD&A in filing order. Prepare the evidence key independently, without rankings,
reconciliation or system output. Include hard cases even when the line lacks usable facts.

Write UTF-8 JSON Lines under `evals/v04/heldout/`. These examples use fictional data.

**commentary_questions.jsonl**

```json
{"id":"h2-001","question":"Why did Sample's R&D rise in the quarter?","issuer":"S","line":"research_development","accession":"a","as_of":"2022-11-01T00:00:00Z"}
```

Use unique IDs, exact entity issuer IDs, glossary line keys, eligible accessions and
timezone-aware public cutoffs. Optional strings `cluster` (defaults to ID) and `category`
(defaults to line) group variants and classify questions. Give variants a shared cluster.

**commentary_labels.jsonl**

```json
{"id":"h2-001","points":[{"accession":"a","passages":["p"],"quote":"R&D increased 17% due to hiring."}],"provenance":{"origin":"model_from_filing","checked_by":null}}
```

Each required point lists one or more alternative passage IDs from that accession.
Every alternative must contain the same nonempty verbatim excerpt in its text. Include
at least one point. Seal both files and the evidence before the guarded CLI runs
`evaluate(workspace, output)`. The runner uses the workspace evidence database and
local concept overrides at one watermark. It opens labels after all systems finish.

## Results

* `commentary_cases.jsonl` and `commentary_summary.json` use D4 retrieval measures.
  R0 uses BM25 on safe, available issuer MD&A. R1 restricts to the requested filing.
  R2 adds line phrases and movement terms. Each question already has one target.
  R3 uses only the product line query and indexes headings with body text, so its
  delta combines both changes. Full rankings precede diversification. Quote rates
  check the first hit against the target filing. Paired tests require every variant
  in a cluster to pass. Crashes count as failures. R4 and R5 remain unrun.
* Production search separately selects one candidate, retries a conflicting sentence
  once with scope filtering and exclusion, and records both attempts. A missing
  movement is a non-claim. `reconciled_on_key` means a reconciled sentence from a
  keyed passage. It does not establish that the sentence answers the question.
* `commentary_review.jsonl` contains the first 30 emitted claims in case order,
  including directional commentary, without labels or scores. Each case emits at
  most one claim. Report any shortfall. The separate model check remains required.
* `commentary_timings.json` isolates observed indexing and search times for this
  pass. It does not measure warm repeated requests or assess a release latency gate.
