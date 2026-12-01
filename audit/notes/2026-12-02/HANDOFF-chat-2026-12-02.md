# Handoff: chat 2026-12-02 (Claude, after the 27 Nov - 1 Dec usage limit)

## Read
Everything added 26 Nov ~20Z to 2 Dec: GLM review (audit/reviews/glm-20261127/), MiMo brief (audit/notes/2026-11-27/), issues #239 #251 #254 #256 #258 #264 #267 #269, PRs #157 #253 #259 #268, K89 and P28 results, cards R92-R106. Summary with checked numbers: project doc claude/HANDOFF-chat-2026-12-02-catchup.md.

## Found and fixed (each with evidence)
1. **Code lane partly broken by our own PR #271** (1 Dec shift): the README-only folder runner/candidates/online-logreg/ made propose.py families() crash and broke runner/test_runner.py::test_readme_lists_all_candidates. So runner/proposals/test_proposals.py (run for every code item, worker/code_job.py CI_TESTS) and test_runner.py failed on main, propose.yml failed (11:47Z), K102 failed 4 times on that alone, K95 on both files. 2 of K103's 3 failures were real reviewer rejects. Fix: **PR #275** (two commits: families() and the test count a folder only once its train.py exists).
2. **worker.yml land step lost reject reasons**: `[ -e "$f" ] && git add` as the loop's last command exits 1 under -e -o pipefail when an allowed new file was not created; 17 "failed before a note was written" entries (K5, K17, K98, K99). K99's lost reason (run 46667945833): test_online.py read stdout bytes as a path. Fix: **PR #276** (workflow file: owner merge).
3. **Stub queue.json on main** from gpt-oss PR #252 (invalid JSON, Q01-Q03 and "// ... remaining items unchanged"; nothing read it). **PR #273** deletes it and adds TrackedJsonParses to tests/test_workflows.py (fails with the stub, passes without). PR #253 (a second stub; description did not match diff) closed.
4. **#258 cache share corrected**: 78.7% ($6.449 writes + $0.645 reads of $9.014), not 64.1%. Comment posted.
5. **Progress vs activity is now a weekly number** (ERNIE #264 F1): progress_7d in audit/periodic/indicators.py, **PR #274** (revised after review). Reading (7 days to 2026-12-01 20:30Z): 89 closures, **1** a measured result (K89); 60 research cards, 24 code, 2 doc, 2 other; 151 worker attempts, 66 failed, 42 research nulls. No closures 29-30 Nov.

## Measured and recorded in the queue (pilot)
- P38: 81 of 82 open items carry no job inputs (top types: experiment 24, build 11, held 10, code_change 8). #254 Gap 1 as written (fall back to work_types) is rejected: an executor needs inputs, not a label. Lever: attach inputs to the 24 experiment items first.
- Filed (origin review): Q86 parked triage (103 parked by last parking run: resplit 54, owner park 18, gate reject 13, no runs 18), Q87 queue.json cost measured before sharding (rule: shard only if lost races cost > 5% of worker runs/week), Q88 adversarial round over fabric/, Q89 ledger vs results of record (K89), Q90 cannot_fail 31 -> 66 classified.
- K91: moved to done, then reverted to open the same session: its own rule closes it when K101 decides (blocked_by K101).
- Issues: #251 closed (tracked by Q86), #239 closed not planned; #254 #256 #264 linked to items.

## Independent review
A fresh agent checked all of the above. It confirmed #273, #276, the queue intake, and the #258 and #253 facts. It found five errors, all fixed the same session: a second test broken by #271 (added to #275); misleading progress classes (#274 revised); the parked count (Q86 and comments corrected); the K91 move (reverted); and the cause attribution overstated in P38 and #264 (corrected). Minor and open: TrackedJsonParses' comment says 167 tracked JSON files, the branch has 166. Q86-Q90 render batch "None".

## Closed out the same session
The owner merged #275, #273, #274 and #276 (2026-12-01 20:36-20:40Z), all green on CI. Reopened: K102 and K103 (redo; K103's note carries its reviewer's ask), K95 after #275; K98 and K99 after #276 (K99's note carries its recovered reject reason).
Unchanged owner items: GLM rec 1 (F006, F033, F011, F009 workflow fixes), #268 and #157 as direction (both drafts), Q29 repo settings.

## Open, in order
1. Watch the five reopened items through the worker; the next weekly audit (Monday 21:43 UTC) is progress_7d's first scheduled reading.
2. P38: attach inputs to the 24 experiment-typed open items (largest measured lever).
3. Q86, then Q90, Q89, Q88, Q87.
4. Hold new scope (#267 Stage 0 included) until progress_7d shows closures with results rising week on week.

## Spend
No paid API calls. Claude subscription only.

## Second pass, 2026-12-02 ~07:10 Brisbane: guards so 1 Dec cannot repeat, and steering to results
Measured: #271 merged with `unit` red (check run on its head); #252 ran no check (tests.yml path filter excluded audit/); main has no branch protection; 9 code attempts lost to the red main (K95, K102, K103).
- **PR #278** worker/queue_ops.py: no code item is claimed while main is red (runs code_job.CI_TESTS, ~40 s, only when a code item is ready; failing checks go to claim.json as main_red). Checked on the real commits: 96cc530 -> red, 14f44d0 -> green. 153 tests OK.
- **PR #279** tests.yml: `unit` runs on every PR and push to main, so it can be made a required check. Owner step after merge: branch rule on main requiring `unit` (repo setting).
- **PR #280** AGENTS.md: "Main stays green" and "Progress, not activity" (result-bearing work first: experiment-type items become dispatchable experiments with rules fixed first; new directions only when result closures did not fall).
- The scheduled Claude shift's prompt could not be edited from this session (denied). It reads AGENTS.md first, so #280 carries the same rules to it once merged.
- Progress lever (from P38): 24 open experiment-type items; 19 are unblocked. Cheapest to make dispatchable need only repository data (e.g. Q87's queue-cost measurement); several need hardware or data the runners lack (Q75 arm64, Q72 perf counters, Q81 writer ids).

## Third pass, 2026-12-02 ~07:55 Brisbane: worker App identity
- Owner set: ruleset on main (requires `unit`, signed commits, no deletion or force push); repo squash-merge only, auto-delete head branches; created the worker GitHub App (installed on exagium only); App ID stored as a secret WORKER_APP_ID, key as WORKER_APP_PRIVATE_KEY.
- **PR #287**: worker.yml land mints an App token (create-github-app-token v3.4.0 pinned f418cff; contents and pull-requests write, checks read, no workflows). Worker PRs run tests.yml normally; results already allowed to merge are squash-merged only after `unit` passes (10 min wait); code items stay PR-only. app-probe.yml (PR-triggered, read-only, honours PAUSE) passed: the installation covers 5kasgard/exagium and can read PRs. `unit` green.
- Dropped unpushed: a workflow_dispatch-based draft (a dispatch run cannot satisfy a required check, GitHub docs).
- Analysis of which part belongs on which platform: project doc claude/forge-foundation-fit-2026-12-02.md (revised after independent review: fix the queue in git first, measure before any move, defer a Workflows port).
- After #287 merges: watch the first worker merge; if the squash merge is refused by the signing rule, the PR stays open with the reason in the note.

## Fourth pass, 2026-12-02 ~08:30 Brisbane: working the backlog (one-queue sweep)
- **Inventory**: queue 229 done, 105 parked, 88+ open; findings register 139 open (130 unique), 81 with no queue item; 13 open issues, 7 open PRs.
- **Parked pile**: every parked item now has a `parked_reason` field (44 piece-superseded, 17 owner-hold, 13 gate-rejected, 10 piece-not-needed, 10 resplit with no parent, 5 deferred-until with their triggers, 4 parked by a closed PR, 1 cut by blind review, 1 superseded). Parked pieces do not block parents (split.py:171). The real stall: only 1 split candidate; 16 high-value parents (P20, P20a, P35, P9, P31, P5e...) were judged not worker-sized by the free splitter and wait 7 days per try: they need a stronger decomposer.
- **Findings**: 30 of the 81 unlinked point at files unchanged since their review. Filed K108-K118 (one file each; known answer first, except K108 test-file defect and K109 dead code, specs fitted); Q91 (8 bench findings, deferred until a bench run, as Q01-Q05); Q92 (52 findings to verify against today's code); workflow-file findings linked to Q66 (owner merges); G1-F104 to Q61.
- **Issues**: closed #1, #113 (older weekly reports), #150 (tracked by P38); linked #103 to P12, #111 to Q62/Q65.
- **Worker PRs** reviewed against their specs after updating branches (CI green): #277 K102, #283 K98, #285 K105 ready to merge (owner; this session cannot merge); #286 K104 closed as superseded, K104 parked.
- **Independent check** found and I fixed: 13 items wrongly labelled owner-hold, K104 without a reason, workflow and pending-pr findings inside Q92, 13 findings cited nowhere (added to Q92), template misfits in K108/K109, test gaps noted in K115/K118.
- Open PRs left for the owner as direction calls: #157, #268 (drafts), #259 (adds LobeHub chat exports to a public repo: check for personal content before merging).
