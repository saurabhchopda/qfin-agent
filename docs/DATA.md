# Evidence and calendars

The [packaged snapshot](../src/qfin_agent/bundled/financials/manifest.json) identifies the SEC
responses and checksums for eight issuers. It contains statement figures, filing metadata and
company identifiers. The comparison demo works without downloading filings. Current MD&A
requires a separate import. The older investigation fixtures remain separate.

## Refresh or extend a workspace

Set `SEC_USER_AGENT` privately to an identifying name and contact address for SEC requests.
Use a known symbol to refresh a stored issuer, or supply a CIK for a new issuer. The example
fetches Microsoft's statements and recent commentary, then checks coverage and replays the
import from local raw files.

```sh
uv run qfin-agent ingest --cik 789019 --commentary
uv run qfin-agent coverage MSFT --json
uv run qfin-agent ingest --issuer MSFT --commentary --from-raw
```

The client fetches submissions, their history and companyfacts. It bounds response sizes,
spaces requests, retries transient failures and stops on a refusal. Keep compressed responses
in the workspace for audit. The optional commentary path reads the latest eight periodic
reports, excludes hidden text and tables from MD&A and records extraction failures.
`--discard-html` prevents later offline re-extraction unless you restore the source files.

Inspect unmapped tags in the ingest response before interpreting a gap. A local
`concepts.local.json` can add a tag to a concept with an entry such as
`{"concepts":[{"id":"revenue","tags":["ExampleReportedRevenue"]}]}`. This is an invented tag
to illustrate the file format. Confirm the statement scope first. Local entries cannot
replace packaged definitions or reuse a tag assigned elsewhere. Re-ingest after changes.
The concept hash is part of each comparison.

## Which evidence counts

- The public clock uses SEC acceptance time through 17:30 New York time on working days.
  Later, weekend and holiday submissions move to 06:00 on the next working day under the
  built-in calendar. This is a reconstruction of availability. The ingest watermark is
  separate and keeps later imports out of an earlier replay.
- Use consolidated USD facts. Prefer a reported quarter. When taking a cumulative difference,
  match starts and publication vintages. A fourth quarter can be a full year less the first
  nine months. Incompatible vintages, unexplained conflicts and broken series can leave gaps.
  A missing denominator or an unsuitable base cannot support a ratio.
- Exclude revenue series more than 200 days stale. Anchor at the earliest of the latest
  eligible closes. Pick the nearest close per issuer, earlier on ties. Closes must fit
  within 45 days of the anchor and of each other. A newer period may therefore be set aside.
  A four-quarter sum can include a 53rd week. Read the reported dates and lengths before
  attributing growth to operations.
- Follow a cell through its input nodes to the source accession, tag, period, unit and
  availability time. The filing link opens the primary document. A tag substitution,
  restatement or identity mismatch deserves inspection even where the arithmetic closes.

See the [metric registry](METRICS.md) for definitions. The general-company template cannot
answer banking ratios, attribute a return to AI spending or supply a forecast from filings.
