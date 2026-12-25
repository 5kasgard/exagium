<!-- recorded_by: author:claude-opus-5-6 (session none) · when: 2026-12-25T02:01:14Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-25-claude-opus-5-6-merge-and-q54

## Summary
- The owner's hypothesis Q54 has its verdict: supported for one decision tree (text and Adult), by a rule fixed before the run; short rules had read mixed the same morning. The proposer's second model works; programs it lost to one missing constant are scored again without a model. Every open change that was finished and reviewed is merged; drafts, #699 and #700 are not.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #585 | experiment.yml: don't drop a verdict when two experiments record at once | `a81c7f75d` | `51432785020 success` |
| #734 | transfer: tighten the train_cp fixture (K385, follow-up to #701) | `40b8385f1` | `51432970997 success` |
| #698 | experiments: a worker-written experiment must give a verdict before it lands | `851923274` | `51433002223 success` |
| #696 | queue: every waiting state gets an automated way out, with a test that walks them all | `5047b5dfd` | `51434056163 success` |
| #695 | worker: every retry and every new split is told why the last attempt was refused | `dcb0b785d` | `51434092816 success` |
| #718 | worker: names, imports and calls are looked up before a review, not guessed (Q100) | `e00fd0931` | `51434127155 success` |
| #715 | experiments: one run answers the six checks that #694 to #700 and #718 fixed in advance | `f95b81a3a` | `51434162633 success` |
| #735 | P5f: do the proposer's anomaly programs hold on new data? (plan fixed first; confirm.yml takes the task) | `a618aa97a` | `51434196296 success` |
| #709 | gate.yml: anomaly is a task option (P3) — owner-only: guard-merge | `95961fa10` | `51434309802 success` |
| #721 | worker: K404 (code): pr | `c0083208e` | `51434353783 success` |
| #738 | router: a streamed call cut at the time limit says what had arrived (no proposer answer since 12-23 12:23Z) | `1ba2636b2` | `51434389676 success` |
| #740 | runner/results: a search that calls no language model beats the proposer on anomaly (trial, record only) | `77f52eede` | `-` |
| #739 | pr_sync: only authoritative merged-to-main PRs close items in review (GPT review of #739; fixes main after #696) | `700ad30a5` | `51473050802 success` |
| #741 | P5f result: the proposer's anomaly programs hold on new data (5 of 5); a search without a model is still better | `a6b97a45a` | `51473771444 success` |
| #742 | runner/results: who has to know first? The search with its building blocks from four sources (trial, record only) | `76ccb3abf` | `51478535487 success` |
| #757 | tier: the code reviewer is told, by lookup, that the item's blockers are done | `cb54f66e0` | `51479521881 success` |
| #759 | Q100: the first 40 of 108 answers of the reviewer test (K407) | `41624092b` | `51482004895 success` |
| #758 | proposer: a second free model for when the first gives no answer | `560a43ace` | `51484359102 success` |
| #761 | tier: room for the reviewing model to finish its answer (1,200 -> 4,000 tokens) | `b2eb8fefb` | `51484546374 success` |
| #540 | worker: R158 (research): research/cards/R158.md | `e33a9fd63` | `51485709080 success` |
| #653 | forge-act: Research audit: contextual capability reuse and bounded delegation | `3bbcb0d0b` | `51693660463 success` |
| #782 | proposals: compile a program that only lacks M_PI with the constant given | `cf3fdad44` | `51693960369 success` |
| #762 | transfer: Q54's rule family from learner to instruction count, with the rule fixed before the run | `38024bad5` | `51693996598 success` |
| #786 | transfer: Q54's rule family, first run: mixed (text leads, adult and digits do not) | `d8524491f` | `51696445537 success` |
| #733 | queue: file Q103, which open findings are really fixed (register-to-queue join, P10 follow-up) | `8fb693031` | `- (queue branch)` |
| #578 | Capture adaptive computation architecture and evidence-first research hypotheses | `eecb24a3a` | `- (queue branch)` |
| #788 | Q100: 79 of 108 answers of the reviewer test (K407) | `2bb736548` | `51704267494 success` |
| #789 | transfer: Q54's next family, one decision tree, with the rule fixed before the run | `6e8ca62ee` | `51702417955 success` |
| #791 | transfer: Q54's tree family, first run: supported; the meter's clock repaired | `dd4dd5b12` | `51705848462 success` |
| #792 | worker: K478 (code): held by the tier for its path only | `4583fc7b2` | `51706583042 success` |

## Measured Runs
- `transfer.yml, rules (step 2)` (run `51694043327`): **mixed** — text 0.3565 against linear 0.3335 for 2,561 instead of 6,975 instructions; Adult and digits no lead. transfer/results/2026-12-25/
- `transfer.yml, tree (step 3)` (run `51702417603`): **supported** — text 0.4035 against 0.3335 (179 against 6,975; like for like 41 against 391), Adult 0.8625 against mlp16 0.8577 (85 against 1,975; 21 against 131). By time it would read mixed: 3 to 5 times faster than linear on text; on Adult, like for like, level with mlp16 and slower than linear, which is a point less accurate. transfer/results/2026-12-25/tree/
- `propose.yml rescore, one run for each batch` (run `45 runs from 51694157604`): **30 of 49 valid** (recounted from branch `proposals` at `af3633a7a`, 02:11Z) — programs that had died in the compiler on M_PI (PR #782): 13 of 23 by GLM-5.3 Flash, 17 of 26 older ones. Three of them are on anomaly's accuracy-cost front of 12 (485 valid programs, dev split): prop-51655906132-0 0.986 for 493,504 instructions, the most accurate of all; prop-51637253322-2 0.9795 for 23,008; prop-49970518520-2 0.9675 for 4,529. No model was called. One batch (run 51700933546, with prop-50270333156-2) was still scoring a slow neighbour then and records itself; the program counts as not valid until it does
- `decisions-probe.yml, reviewer test day 2` (run `51694200283`): **no verdict yet** — 79 of 108 answers in (#788); one call met the rate limit and is asked again

## Next Priorities
- K407: third and last dispatch on 2026-12-26 after 00:30Z: `gh workflow run decisions-probe.yml -f checker=review:q100-facts` (29 calls), then commit rows.jsonl; probe.decide gives the verdict. This chat has set itself a wake-up for 00:35Z to do it; if the rows are not on main by 26 December 03:00Z, do it by hand.
- Q104 (new): the tree as a baseline of the runner's label tasks, rule in the item. It may make many cheap proposals dominated: compare the proposer's front hits before and after.
- P3 is open again: #709 is merged. Next is a pre-registered test-split plan for anomaly. One look at that split: put the best program however found, a textbook detector and the best rescued one (0.986 on dev) in one plan.
- #726 (run() telemetry, Q101) was stacked on #698, which is merged. It needs main merged in and one independent look at its last version; two reviews found real faults, both fixed.
- #699 and #700 (another Claude chat) wait for GPT's second look. No new mail from GPT up to 2026-12-25 02:04Z. The mail connector was away from 00:53Z until then, so the work on `transfer/` was not reserved.
- The announced comparison 'who has to know first' on optdigits, text and Adult is not done.

## Spend
- $0 on the repository's providers by this chat's own runs, except about $0.02 for the worker's three attempts at K382 (Claude Haiku 5.5) and the tier's reviews. 40 free Groq calls. The rest is GitHub's free runners and this chat's own usage (five separate review agents on 12-25: three Claude Sonnet, two Haiku).

## What was decided, and by what
- **Merging:** the owner approved merging whatever its data fully supports and has been posed for review (chat, 2026-12-24 06:20 and 10:21, repeated 12-25 09:56 Brisbane). Each merge to main had green checks and the tree that was simulated before it, and each change was checked by something other than its author: a separate agent, or a script that recomputes the claim. #733 and #578 went to the queue branch, where no such check runs; `render.py` accepted the merged queue.
- **#653, #578 (GPT's notes) and #733 (Q103)** had waited since 12-16 to 12-23. #653's queue counts were recomputed from its pinned blob and all agree. #575 was closed: its files were already on main. #763 was closed at 00:08Z, because the second model works and needs no replacement. Another Claude chat reopened it at 03:57Z, noting the owner's word that both are good to have, and merged it as 16d52d50e at 05:08Z: it now adds a third model on another host and replaces nothing.
- **P3** is open again and **Q54** closed, both by their own rules.

## Corrections to earlier statements of this chat
- "The program proposer still has no working model" (12-24, 12:03 Brisbane) was wrong by the evening: GLM-5.3 Flash answered 104 of its first 156 calls, 24 answers were valid.
- "A free worker wrote the learner" was wrong: the worker's coder is Claude Haiku 5.5 on the paid API ($0.022 for three tries).
- The native times of transfer.yml since PR #21 (2026-11-20) are void (polling wait). Only the two runs of 12-25 had used it; fixed in #791.
- For text and Adult, transfer.yml's eval items are the runner's sealed test split. Rules and tree have used them once each, outside the ledger gate and against K383's wording ("dev"). It is written in both records.
- Q54's "supported" counts instructions. By native time it would read "mixed"; both are in the record.

## Traps met
- `subprocess.run(timeout=...)` must not be used around a clock: it polls.
- A planted fault that makes a C program loop for ever leaves it running when the test is killed: three of them slowed this machine for an hour. Look with `ps` before timing anything.
- `transfer/PLAN.md`, the scripts and `transfer.yml` are frozen against the plan commit given at dispatch: a repair of the meter needs a new registration before the next run.
- `sim.sh` and `merge.sh` (below) need the PR's head fetched first.
- A benchmark's lead can hang on how the baseline's program is written: on Adult linear needs 397 instructions in the generic program and 34 in its own.

## Evidence beside this file (`evidence-chat-2026-12-25/`)
- `cp/`: the length test of the rules (question written first), the regrouped learner's check, planted faults.
- `tree/`: the tree's exploration (question written first), both rehearsals' script, planted faults, the times measured again.
- `mpi/`: the 22 programs scored locally before #782, the count of all that died on the constant, and the script that scored their batches again (each program's result is on the `proposals` branch).
- `reviewer-text/`: the four small tests behind #757.
- `tools/`: `sim.sh`, `related.sh`, `merge.sh` as used for every merge.
