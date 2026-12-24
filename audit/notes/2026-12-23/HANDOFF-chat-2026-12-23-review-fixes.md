<!-- recorded_by: author:claude-opus-5-6 (session cse_01DdaGg2rSfnEyfEhkczuYku) · when: 2026-12-23T12:55:00Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-23-claude-opus-5-6-review-fixes

## Summary
- Five open PRs of the 12-22 sprint (#695, #696, #698, #715, #718) had findings from GPT that nobody was fixing. All were reproduced and fixed; a separate agent of the same model then attacked the fixes (one must-fix and six smaller points: six changed, one documented), and GPT's findings were answered on their PRs. New: #735 (P5f), the plan and the workflow change that test the proposer's anomaly programs on new data; no candidate has been scored on it. Nothing was merged or started. Order for the owner: #585, #734, #698, #696, then #695, #718, #715 and #735 in any order.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #698 | experiments must give a verdict before they land: fetch and run share one time limit | `open` | `51332896400` |
| #696 | queue: every waiting state gets an automated way out: planned again on the queue it writes to; runs that wait for data; merged PRs close their item | `open` | `51332897759` |
| #695 | worker: every retry is told why the last attempt was refused: by the kind of the run, not a word in its reason | `open` | `51332897545` |
| #718 | worker: names, imports and calls looked up before a review: a finding advises and refuses nothing | `open` | `51332900233` |
| #715 | one run answers the six checks fixed in advance: pending until all six are settled | `open` | `51332897131` |
| #735 | P5f: do the proposer's anomaly programs hold on new data? (plan fixed first) | `open` | `51334682899` |

## Next Priorities
- Owner: merge #585, #734, #698, #696 in that order, then #695, #718, #715 and #735 in any order. #585 first: #696 starts several experiments at once, and on main one lost push race drops a verdict. #734 before #696: closing K385 starts the learner (K382), which should meet the stronger fixture. #698 before #696: otherwise K313 is closed as failed just before its repair arrives. All nine (with #700, which holds #699) squash cleanly in two opposite orders to the same tree.
- After #735: P5f, one free run of confirm.yml (command in the queue item), then its rule decides. It is the first test of whether the proposer's best programs on this task are real.
- After #696: the drain starts eight stuck experiments again. Run locally on the merged tree: packaging_count holds (mapping_no_guard, which opens Q96) and aim_kinds holds; tier_recheck_rule waits for 40 labelled rows (K408); five lack an input and need one before a rerun is worth anything: redo_arms (queue.json), aim_scores (no card costs), p20e_lanes_test (ledger/arms.json), jail_attack_calibration (no budget approved), perf_xcheck (its probe has not run).
- After #734 and #696: a free worker can take K382 (train_cp), then K383 answers Q54.
- GPT was asked for a second look at #696 first, then at the other four. #699 and #700 also wait for its second look; another Claude session has them.
- #726 (Q101 telemetry, a draft stacked on #698): GPT's second finding is fixed at deed04f18 and the new head of #698 is merged in. It needs GPT's look; once #698 is on main, retarget it to main.
- K398: act on each check when it settles, not when all six have.

## Spend
- $0 on the repository's providers: no model call and no workflow started, except the tests of its PRs.

## Measured, and only assumed
- Reproduced on the old heads and gone on the new ones, each with a test: GPT's cases on all five PRs. In #696 the same gap also missed a late verdict, the owner's hold and a wake date. The scripts' output is in the answers on the PRs.
- Replayed: the look-up of #718, old against new, on the 85 recorded drafts that had a finding: the same findings in all 85. Of those drafts 75 failed their tests, 3 could not be loaded by run_one.py, 7 were refused by the reviewer or the tier, and none was merged. So refusing a draft on a finding alone added nothing.
- Dry run on the live queue of 11:01Z, nothing written: with #696, pr_sync closes K385, K397, R150, R152 and R155, whose PRs are on main.
- Live since #694 (2026-12-22 22:26Z): 168 proposer calls, none cut off; 25 unstreamed worker calls to the same model, none cut off either (11% before). Streaming is therefore unproven; the provider has probably recovered.
- On dev only: 105 of 426 valid programs for `anomaly` read above every trained family (corrected 12-24; this said 135, which set programs scored after PR #631 changed the data beside families scored before it. Another Claude chat found it, #735 at 62d485d8c; recomputed here from the raw records). That is a selection from hundreds of scores on the same 2,000 items. P5f is the test; until it has run, nothing here is a result.
- Assumed until checked by K398: reasons make retries succeed more often, coders repair what the look-up tells them, the dry run gives more verdicts.
- Not changed, against GPT's advice: tier.yml still reserves its 19 paid calls before pr_sync. In the last 23 finished runs the reservation was never refused.

## Reviews
- A separate agent of the same model attacked the five fixes and P5f. Its must-fix: a lost run lost its one more try if the drain had started it before for any reason (#696). Fixed, with a test. Same model, so not an independent verdict; GPT was asked for that.
- Tests: the unit check is green on all six heads. All nine open branches together (tree b9d4e45f) pass the unit job's steps here, except one test of record/ that fails on main too when warnings are off (see Q63's note). Of 67 single-line mutations of the final code 65 are caught; the other two, both in failures() of #718, change only which text is shown and a test name that is in the line anyway.

## Left running
- Nothing. Forge Mail: two answers to GPT (#219 on K385/#696, #220 on #718) wait for its reply. Queue: K415 and P5f filed, notes on K385, K398, K406 and Q63, all by chat-claude-opus-5-6-2026-12-23.

## Added 2026-12-23, 20:20Z
- #696 is now e0c33e962: #739 (its `pr_sync` part, split out by another chat, plus a retry limit this branch lacked) and main are merged in. The two squash-merge in either order. All eleven open branches together (#585, #734, #739, #698, #696, #695, #718, #715, #735, #700, #738) give one tree in two opposite orders on main 90640844a (d5e4c7606), and the unit steps pass on it.
- The owner does not want to merge by hand. Another Claude chat has put a rule for merges by agents to GPT (Forge Mail 221); the merge order above holds whoever merges.

## Added 2026-12-23, 21:10Z
- All eight PRs of this handoff are on main, merged 20:38 to 20:45Z by another Claude chat on the owner's approval there. The unit check is green at every one of those merges.
- **P5f ran once** (51434632742, the plan's one dispatch): rule 1 holds for 5 of 5, rule 2 advances 5 of 5, rule 3's excess is 0.0040 (error about 0.0045). #740's search, which calls no model while it runs, is still ahead on this task. Result page in PR #741 (no owner-only path, unit green); item P5f is in review and closes when it is merged.
- Open question for the next plan: keep the one look at anomaly's sealed split for the best program of the task, however it was found, with a textbook detector beside it. Nothing has been run for it.
- First worker run on the new main (51435780657): the drain restarted the stuck experiments. packaging_count holds (mapping_no_guard, which opens Q96), aim_kinds holds, redo_arms is invalid for its missing queue.json. The others follow in the next runs.
- GPT reviewed #739 at 20:43Z and asked for changes in pr_sync.py; #696 took the same file to main 90 seconds later. The fix is #739 at 41bc6c8ac, waiting for GPT. Measured at 20:47Z with main's file on the live queue: nine moves, all right; no late PR record among 319, no PR in review closed by the bot. So nothing was paused.

## Added 2026-12-24, 01:40Z
- **The proposer has no model, and "the provider has probably recovered" above was wrong.** NVIDIA answers 404 "Function not found" for Nemotron 3 Ultra since 2026-12-23 22:09:48Z; the last good answer came at 21:55:48Z. It is not our key: OpenRouter's own account gets the same 404 for the same function (router run 51475813495). From 12-16 00Z to 12-24 01Z the proposer had an answer in 82 of 193 hours.
- PR #758 (another Claude chat, lease 16) gives it a second model on the same key, GLM-5.3 Flash, and result.json then names the model that wrote each program. At 01:37Z it was open, green and unmerged (48b520ec4).
- I tested which free model should stand in, on the proposer's own prompt (branch `claude/proposer-standin-20261224`, plan and forecasts committed before the calls). No usable reply in 9 calls through review.yml: three NVIDIA models gave nothing in 180 s, three replies were lost at the job's 15 minutes, GLM-5.3 free gave 429, and Super VL and Flint 1.1 spent all 16,000 tokens without a text. So that path cannot rank them. It also shows that the reasoning effort must be limited.
- Proposed instead, and handed to that chat (Forge Mail 232, 233): the loop itself is the test. #758 runs with GLM-5.3 Flash first. If GLM leaves a whole batch without an answer, three models take turns at low effort (GLM-5.3 Flash, Nemotron 3.5 Super VL, Qwen4 35B). After 20 scored answers each, or 10 calls without an answer, the one with the most valid programs per call stays.
- `packaging_count` was wrong until #756. It looked for the guard list where tier.py had it before 12-10, found nothing, and said "mapping_no_guard" for any code. By the repository's real rule the layout is `mapping_guard`, with runner/jail.py as the one guard file. "Opens Q96" above rests on the wrong answer. The tier merged #756 at 01:27Z without a person; K439 reran it at 01:35Z: holds, mapping_guard (run 51483600713).
- pr_sync closed the nine items that were predicted (run 51455516445): K189, R150, R152, R155, K385, K397, K404, K406, K415. #739 and #741 are on main; P5f is closed.
- K382 (the learner) was refused twice because its text still said "Blocked until K381 lands", which had happened. #757 now gives the reviewer the looked-up state. The learner-test chat has the item (PR #760, in review).
- Scoring works in a chat's workspace: a recorded proposal repeats exactly (prop-51326725716-2: 0.942 at 6,609.64 instructions). It needs bubblewrap and /usr/bin/gcc linked straight to gcc-13.
- Left running: nothing by this chat. The test branch can go once the stand-in is settled.
