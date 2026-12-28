# Held-out run log

The first seal is [code.json](heldout/code.json) in commit 7479076. No held-out
filings had been acquired at that point. The code revision is 93f03f8.

| Attempt | Input commit | Purpose | Systems |
|---|---|---|---|
| 1 | 9ef0bb3f4d2444b1300d124e57fc4f5a599f33c5 | Preregistered H-1 and H-2 evaluation | Offline S1, S2, S4, S5 and R0–R3 |

The [input manifest](heldout/manifest.json) pins the raw bytes and local evidence database.
No local tags were added. The legacy parser could not build a JPM income statement.
Its name and the bank questions remain in the test. All other new firms have legacy
documents. Live comparisons and neural retrieval were not run.

## Attempt 2 · development only

Input commit 0ab942007d4097d0dba1708cf4989abb2ac1ee3e. The first study is complete. Both samples are development data
from this point. The first attempt missed Adobe's software R&D tag in H1-045. After checking
the printed statement, we replayed the same raw responses for Adobe in a separate workspace
with [one local addition](heldout/adobe.local.json). The same frozen code, questions,
keys, scoring and systems ran on the new input. No further labels were collected or changed.
The original [first results](results/heldout/summary.json) remain the held-out estimate.
The [adapted results](results/adapted/summary.json) measure sensitivity to that change.

## Attempt 3 · development only

Input commit baf094965842cec9e59488dd5ce530126c12e93b. Rerun the same offline systems on the same adapted workspace
after the separate checker identified two misleading first-run headlines. Limit partial
rankings to comparable issuers and state when no eligible company gained. No change
to arithmetic, keys or scoring. The [post-review results](results/headlines/summary.json)
are separate. The active seals in this directory identify the original run. Check out
the registered input commit for each subsequent attempt to use its exact seals.
