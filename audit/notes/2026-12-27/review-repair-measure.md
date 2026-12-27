# Review repair (#488) and script repair before the second review (#552) measured, 2026-12-27

Scheduled read-only measurement, Claude (routine trig_015X1FHN7i6eTiM2Yuj6W1oF), run 2026-12-27 00:37Z. No code, queue
or settings changed. Rules applied as fixed on 2026-12-16 (in the routine's prompt, before #552 ran).
Scope: worker.yml code drafts on this repository, from #488's merge (2026-12-11T11:46:04Z) to 2026-12-27T00:36Z.
#552 merged 2026-12-16T10:06:20Z.

## Sources
- 646 `draft` artifacts created since #488's merge (`gh api repos/5kasgard/exagium/actions/artifacts?name=draft`, none
  expired); 545 hold a `draft.json` (code drafts). 99 drafts have a `review_repair` entry (one round each; `alt` has none).
- Fields (`worker/code_job.py` on main, lines 487-520): a round reached the second review when its step has `verdict`;
  `script_repair` is present when #552's extra coder call ran.
- Landings: closed PRs whose head is `worker/<item>-<run_id>` with `merged_at` set, matched to the draft by run id
  (not queue `done`).
- Spend: `worker-runs:ledger/calls.jsonl`, `engine == "anthropic"`, `usage.cost`, since #488's merge.
- Check: the 20 rounds before #552 reproduce the 2026-12-16 baseline exactly (20 rounds, 9 reviewed, 4 approved;
  audit/notes/2026-12-16/pr488-measure.md).

## Review repair rounds
| window | rounds | unparsed | reached 2nd review | approved (reject -> approve) | approved / reviewed | script repair ran | then reviewed |
|---|---|---|---|---|---|---|---|
| #488 merge to #552 merge | 20 | 2 | 9 (45%) | 4 (20%) | 4/9 | 0 | 0 |
| after #552 merge | 79 | 4 | **64 (81%)** | 33 (42%) | **33/64 (52%)** | 33 | 22 (12 approved) |
| all since #488 | 99 | 6 | 73 (74%) | **37 (37%)** | 37/73 | 33 | 22 |

After #552, 42 rounds reached review without needing the script repair (21 approved); the script repair carried 22 of
its 33 rounds (67%) to a review. Without it, reach after #552 would have been 42/79 (53%).

## Rule for #488 (fixed 2026-12-16)
99 rounds (>= 40), so the rule decides. Holds at >= 25% reject -> approve: **37/99 = 37%. Verdict: holds.**
Caveat (recorded, does not change the fixed rule): 59 of the 99 rounds ran with #552, which raises reach. Excluding
the 12 approvals that needed #552's script repair, it is 25/99 = 25.3%, still at the hold line; on the 20 pre-#552
rounds alone it was 20%. The runs-per-landed-item tiebreak was not needed and was not computed.

## Rule for #552 (fixed 2026-12-16, before it ran)
Holds if reach >= 65% (baseline 9/20 = 45%) and approve among reviewed >= 4/9 (44%); dropped if reach < 55%.
Reach 64/79 = 81%; approve among reviewed 33/64 = 52%. **Verdict: holds.**

## Landings and spend
- Repaired drafts that landed (merged PRs): **4 of 99** rounds (#489, #648, #649, #798); 3 of them had the repair
  approved. 1 of 20 before #552, 3 of 79 after.
- Of the 37 approved repairs, 22 opened a PR and **3 were merged**. The approval now mostly does not turn into a
  landing; where the other 19 stopped (item test, CI, tier) was not measured here: hypothesis, the item's test or the
  `unit` check after apply.
- Worker PRs merged that were created since #488's merge: 64 (64 distinct items): 6 merged before #552, 58 after.
- Anthropic spend since #488's merge: $1.98 in all ($1.19 worker runs, $0.53 split, $0.26 tier) -> **$0.031 per landed
  item** ($0.019 counting worker runs only). Before #552: $0.149 / 6 = $0.025; after: $1.835 / 58 = $0.032.
  Worker Anthropic spend is mostly `claude-haiku-5-5` in the `coder` slot ($0.91); runs with a review repair cost
  $0.33 of the $1.19, runs where the script repair ran $0.155.

## Next step (proposal, not done here)
Both changes stay. The loss has moved from the review to after it: 37 approved repairs gave 3 merges. A follow-up
item (shift files it through `worker/queue_ops.py`, `origin: follow-up`) should measure where the 19 approved-but-
unmerged repair PRs stopped, from their run notes, before any further change to the repair loop.

Scripts: run from the routine's scratchpad (artifact zips parsed with Python; counts only); not committed.
