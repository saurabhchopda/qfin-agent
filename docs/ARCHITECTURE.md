# How a comparison becomes a report

The CLI and HTTP endpoint both call [ComparisonService](../src/qfin_agent/comparison/service.py).
The browser submits the same request and displays the stored response. To follow a concrete
example, open the [generated comparison](comparison-example.md) and trace an operating margin.

1. **Pin the question.** The rule parser resolves the issuers, requested measures, change
   versus level, eligibility conditions and window. Ambiguity produces a question for the
   researcher. Unsupported concepts stop here. An ingest sequence and public cutoff limit
   the [available evidence](DATA.md) independently.
2. **Align first.** Build one panel per issuer, choose a common anchor and record each selected
   quarter, its length, any skipped filing period and any excluded company. These dates are
   fixed before a calculation or commentary search.
3. **Compute and compare.** Per-company branches return typed cells. A value has a calculation
   node whose inputs lead back to statement facts. A missing value has a reason. For a trailing
   operating margin, divide operating income summed over four quarters by total revenue over
   the same quarters. Subtract the previous margin before rounding to basis points. The ranking
   applies the requested direction and conditions. A bridge shows how reported cost shares
   contribute to a difference and preserves an unexplained remainder.
4. **Challenge the reading.** The [graph](../src/qfin_agent/comparison/workflow.py) can fan
   out for line-specific passages and then checks alternative definitions, omitted matching
   quarters, comparability and missing inputs. A quotation can support a statement about what
   management said. Arithmetic alone cannot identify a cause.
5. **Verify before rendering.** The [verifier](../src/qfin_agent/comparison/verify.py) reads
   the stored evidence and independently evaluates the calculation graph, time bounds, ranking,
   bridge and report references. Failed eligibility withdraws the draft. Unsupported commentary
   can be removed without losing a verified table. An unresolved numeric objection withdraws
   the comparison. Optional feedback permits one correction using existing evidence.
6. **Save and replay.** Each result has a content-derived `cmp-` ID under `comparisons/`.
   Timing, trace ID, ingest watermark and usage are stored separately. `show` reads the saved
   result. `verify` reruns an offline request at its recorded watermark when the code and
   registry versions match. Model runs are playback only. Old investigations retain their
   own schema, IDs and `runs/` storage.

## Boundaries

A model can select from constrained menus or raise a commentary objection. It cannot write
a numeric cell, choose the winner, or approve arithmetic. The offline path needs no provider.
Default ceilings are 16 model attempts including retries, 48 tools, three concurrent provider
calls and a 60-second deadline. The graph allocates shares before fan-out and reserves capacity for
review. Timeouts and invalid responses trigger logged fallbacks. Two HTTP comparisons may
be active at once. Extra requests receive HTTP 429.

Use the [API schema](openapi.json) for request and response types. The server is intended
for a trusted local machine and has no login. Ingestion is a CLI operation. Data written to a
workspace includes question text and selected evidence. Treat exports as copies of that data.
