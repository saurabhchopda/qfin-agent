# Defects found in the first version, and how each is held fixed

Every row was reproduced against commit `be8cee0` before the code changed. "Before" is the
observed output. Tests live in `tests/regression/`.

| ID | Defect | Before | After | Test | Trade-off |
|---|---|---|---|---|---|
| D01 | Approved size never reached the simulator | 5% approved, 50% or 100% simulated | Filled weight equals approved weight | `test_ledger.py::test_d01_*` | Oversized targets are blocked, not trimmed |
| D02 | A model could overrule a rejection | Policy `reject`, final answer `buy` at 0.99 | Policy is the last step and never sees model text | `test_research_path.py::test_d02_*` | The second model call is gone |
| D03 | New buyers earned the overnight gap | 10% on a 100 to 110 gap | 0%. Existing holders earn it | `test_ledger.py::test_d03_*` | Assumes the whole order fills at the open |
| D04 | A rejection sold the holding | HOLD mapped to weight 0 | Shares unchanged | `test_ledger.py::test_d04_*`, `test_policy_contract.py::test_d04_*` | Existing breaches persist until someone reduces |
| D05 | Undocumented shorts, reported as longs | +10%, 0%, -10%, 0% | Long-only. SELL exits to cash | `test_ledger.py::test_d05_*` | Shorting is not supported at all |
| D06 | Replacing a holding double-counted it | 5% to 5% projected 105% gross | Old weight is subtracted first | `test_policy_contract.py::test_d06_*` | None |
| D07 | A flagged trade kept its full size | `flag`, `buy`, 5% | `review` approves no weight | `test_policy_contract.py::test_d07_*` | More runs end in review |
| D08 | One drawdown blocked trading forever | Rejected at a new equity high | Uses current drawdown. The maximum is recorded | `test_policy_contract.py::test_d08_*` | See note 1 |
| D09 | The Finnhub key was printed in logs | `token=SUPERSECRET` | Sent as a header. httpx logs are quiet | `test_research_path.py::test_d09_*` | None |
| D10 | No-key startup crashed | `ValueError` | Lexical retrieval, then an explicit abstention | `test_research_path.py::test_d10_*` | No stance without a model |
| D11 | Policy ran on an invented portfolio | 35% cash, 65% gross, no positions | No portfolio means `review` | `test_policy_contract.py::test_d07_d11_*` | Callers must supply holdings |
| D12 | Unsupported claims were accepted | "Revenue rose 900%" from weather text | Exact quotation and number check | `test_research_path.py::test_d12_*` | A misread but genuine quotation still passes |
| D13 | Pickle index loading was enabled | `allow_dangerous_deserialization=True` | The loader is removed | `test_research_path.py::test_d13_*` | The index is rebuilt per run |
| D14 | Generic news was tagged with the ticker | An oil story tagged AAPL | Generic feeds must name the ticker | `test_research_path.py::test_d14_*` | Stories using only the company name are dropped |
| D15 | Malformed model output was trusted | `NaN` confidence became 1.0 | Strict schema, otherwise abstain | `test_research_path.py::test_d12_d15_*` | None |
| D16 | Limits accepted -300% and NaN | Accepted | Rejected at load and again in policy | `test_policy_contract.py::test_d16_*` | None |
| D17 | Bad sessions flowed into returns | NaN total return, duplicates accepted | Rejected with the date | `test_rolling_and_sessions.py` | See note 2 |
| D18 | "Walk-forward" fitted nothing | 180 observations over 120 dates, 3 resets | One ledger, labelled diagnostic windows | `test_rolling_and_sessions.py` | See note 3 |
| D19 | The notebook could not run | `SyntaxError` | Rebuilt from the current code. The CI workflow executes it | `.github/workflows/ci.yml` | None |

1. A portfolio that has exited fully to cash cannot recover its drawdown, so new buying stays
   blocked until a person resets the peak. That is deliberate and has its own test.
2. One missing weekday cannot be detected without an exchange calendar. Gaps over seven days are
   rejected. Early closes are treated as complete at 16:00 New York time.
3. The old "fundamental" score in simulations was the price trend relabelled as sentiment. It is
   removed. Simulations now say they are price-only and make no claim about filing analysis.

## Removed because it claimed more than it did

- **Debate transcript and consensus strength.** The graph was a single pass and no component read
  another's argument.
- **Confidence scores.** They were hand-set constants, never compared with outcomes.

## Migrating from 0.1

| 0.1 | 0.2 |
|---|---|
| `final_recommendation`, `confidence`, `debate_transcript` | `recommendation` (an opinion) and `policy` (the decision) |
| `RiskDecision.APPROVE / FLAG / REJECT` | `PolicyDecision.APPROVE / REVIEW / BLOCK / NO_TRADE` |
| HOLD meant weight 0 | HOLD means no trade |
| SELL meant a short | SELL means exit to cash |
| `PortfolioState.gross_exposure` | Derived from positions. Cash plus positions must equal 1 |
| `--position-size` (default 100%) | `--target-weight` (default 5%, subject to policy). The old flag still works |
| `--walk-forward`, `--train-bars`, `--test-bars` | `--rolling`, `--warmup-bars`, `--window-bars`. The old flags still work |
| `SUPERVISOR_LLM_MODEL`, FAISS index files | Removed |

## v0.3 regressions

The initial focused run against `f49a80b` failed 32 of 38 newly written tests. The earlier
227-test baseline was green. [Regression tests](../tests/regression/test_grounding.py) preserve
both fixes.

| Defect | Observed behavior | Current check |
|---|---|---|
| Direction of a yes/no question | A decline question could receive “Yes. Operating margin improved.” | Compare the requested predicate to the calculated direction, including unchanged. Use a factual headline for compound or ambiguous wording. |
| Reading a real quotation backwards | “Rose by 5 basis points” could be supported by “fell by 5 basis points” | Check complete sentences, signs, units, direction, issuer context, period, scope and negation. Only narrow extracts and equivalent terms are accepted. |

[Investigation tests](../tests/e2e/test_investigate.py) also exercise mismatched issuer text
inside an otherwise eligible filing, partial failures, conflicting direction and independent
review. The disclosure verifier rejects ambiguous support. That can reduce coverage.
