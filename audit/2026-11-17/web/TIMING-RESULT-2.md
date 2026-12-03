# P21 timing test, round 2: result (plan TIMING-PLAN-2.md, committed at 5982231 before either arm ran)

Run 2026-12-03 about 06:45Z. The truth was recomputed at 5982231 and was identical to round 1's. Both arms were fresh Sonnet agents. The table arm got round 1's prompt unchanged; the web arm got the same prompt plus the harness's `view` command.

| Q | truth | web | table |
|---|---|---|---|
| 1 P11 unlocks | P6 P12 P13 P15 P16 P19 | exact, 1 action | exact |
| 2 waits on owner | P16 Q29 Q83 | exact, 1 (saved view) | **wrong**: added P7b, whose prose says it "waits on the owner" for a key, but the record does not link it |
| 3 writes in store/ | P11 P25 | exact, 4 | exact |
| 4 uncarried high findings | Z1-F003 Z1-F004 Z1-F012 | exact, 1 (saved view) | exact |
| 5 before P21; informs P21 | none; 9 items | exact (9 of 9), 1 | **wrong**: 4 of the 9 found, plus R22, which does not inform P21 |
| total | | 5 exact; 8 tool calls (harness count), 62 s whole run | 3 exact; 18 tool calls (harness count), 101 s whole run (self-reported about 12) |

## Verdict by the rule: holds
The web was more accurate (5 against 3) and used fewer actions (8 against 18, by the harness's count). The forecast (5 to 10 actions) held.

## What it shows, and what it doesn't
- **Saved views pay off:** the two questions with a view took 1 action each, against 15 and 8 in round 1.
- **Q3 is still the slowest on the web** (4 actions): a folder's panel lists only items that touch that exact path, not items writing inside it. The next fix is a folder node that rolls up its children.
- **The table arm's accuracy fell from 4 to 3** on the same files and prompt, so the variance between agents is large.
  - Its two misses both come from links that live only in prose or only in queue.json: informs, and P7b's waiting on the owner.
  - The cheaper fix for the table is to render informs and touches columns.
- **P7b:** its prose says it waits on the owner for an API key, but its record does not say so (`needs` is not "the owner"). That is a record gap; the web follows the record.
- **Limits:** one agent per arm per round, an agent standing in for the owner, and two questions that had views built after round 1 asked them. This is the cheapest test the item names, not a benchmark.
