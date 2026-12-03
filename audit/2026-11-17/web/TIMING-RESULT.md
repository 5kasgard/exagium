# P21 timing test: result (plan in TIMING-PLAN.md, committed at 3aad97f before either arm ran)

Run 2026-12-03 about 06:30Z. The truth was recomputed at 3aad97f and was unchanged from the plan. Each arm was a separate Sonnet agent that saw neither the plan's truth, this chat nor the other arm.

| Q | truth | web: answer / s / actions | table: answer / s / actions |
|---|---|---|---|
| 1 P11 unlocks | P6 P12 P13 P15 P16 P19 | exact / 48.8 / 16 | exact / 23.8 / 5 |
| 2 waits on owner | P16 Q29 Q83 | exact / 302.4 / 15 | exact / 0.0 / 1 |
| 3 writes in store/ | P11 P25 | exact / 37.0 / 9 | exact / 5.5 / 2 |
| 4 uncarried high findings | Z1-F003 Z1-F004 Z1-F012 | exact / 220.1 / 8 | exact / 5.6 / 3 |
| 5 before P21; informs P21 | none; 9 items | exact (9 of 9) / 2.4 / 1 | wrong (3 of 9) / 0.1 / 1 |
| total | | 5 exact / 610.7 s / 49 | 4 exact / 35.0 s / 12 |

The table's 0.0 s on Q2 is 24 ms, from a single grep. Agent-reported seconds include model time, as the plan said.
Independent counts from the harness (each agent's whole run, including its date calls): web 43 tool calls in 635 s; table 12 tool calls in 70 s. The arms' own action counts (49 and 12) were used above. The verdict is the same with either count.

## Verdict by the rule: fails
The web was more accurate (5 against 4), but not cheaper in actions (49 against 12). The forecast held for Q5 only.
- On Q1 and Q3 the panel had the answer, but the search helper and focus mode cost extra steps.
- On Q2 and Q4 the web lost badly.

## Why the web lost actions (from the web arm's notes, checked against the page code)
1. **Search ranking:** search takes the first node whose id *or* title contains the text. "OWNER" therefore lands on Q54, whose title says owner, not on the OWNER node. The arm reached the owner's links only through P16's neighbourhood.
2. **Search inside focus:** with focus on, search only looks among the nodes already drawn, so a second search silently stays on the first node.
3. **Finding status:** a finding's panel does not say its status, so the arm had to assume that drawn findings are open. They are: only open findings are drawn.
4. **The harness's `tap`:** it matched the first label *containing* the text, not the exact label. That is a defect of the test harness, not the page.

## Why the table lost Q5
QUEUE.md has no informs or touches columns. Those links exist only in queue.json and in prose, so grep found 3 of the 9 items that inform P21.

## Protocol notes
- The web arm wrote panel text to a file and tried a Python parse, which the session's permission check blocked. It reports not using that file, and it piped the helper's output through grep for Q4.
- The table arm noticed register drift: Q82 is tagged "(open)" in the register but is done. That was already known: Z1-F003 and Z1-F012.

## Next
- Fix 1 to 3 in the page and 4 in the harness.
- Re-run with a new plan fixed beforehand, with the same rule and fresh arms.
- Separately, the table renderer could gain informs and touches columns. That would be a cheaper fix for the table's one miss.
