<!-- recorded_by: Claude Opus 5.5 / chat · when: 2026-12-08 19:25Z · kind: measured (Actions API, job logs, queue cited) -->
# Handoff: chat 2026-12-08 19:25Z: state check after the Antigravity waves

## Finding: the worker and propose chains have been dead since 2026-12-07 19:20Z
- Runs 47900111792 (worker), 47900089528 (propose) and 47899804150 (notify) are `queued` on 51d8f3a06 with **zero jobs**:
  a GitHub-side ghost. They will never start.
- worker.yml's guards count any queued run as busy: `idle` logs "a worker run is already queued or running (1)"
  (runs 47991327708, 48110107419), and `chain` uses the same `queued` filter. So no run has dispatched another since;
  the worker runs only when GitHub fires its hourly cron: 2 of about 24 slots (12-08 05:04Z failed on a changed fact;
  12-08 16:46Z idle, generated K185).
- The propose restarter sees the same ghost ("propose: queued/ on 51d8f3a06: nothing to restart").
- Effect: 68 items "can run now" while the worker sits idle; last queue claim was K184 on 12-06 21:04Z.

## Fix (done 19:30-19:40Z, owner gave full permission in chat)
1. Cancel, force-cancel and delete of the 3 ghost runs all refused by GitHub (409 "has not been queued yet", 403 on
   delete). They stay listed until GitHub clears them.
2. **PR #415** (`fix/ghost-queued-runs`): idle-wait, idle-failure and chain guards count a queued/pending/waiting run
   only if created under 30 min ago; the propose restarter also restarts when its newest run is queued over 30 min.
   Checked on live data (new filters 0, old 1); tests run 48142763018 green. **Open: the owner merges it** (worker.yml
   is a person-merged path; auto mode blocked Claude's merge). Until it merges, each run's chain still sees the ghost
   and stops, so the loop runs only on cron and manual starts.
3. Started by hand: worker 48143951632 (claimed K185, draft done, test running at 19:40Z) and propose 48143957601.

## Other state (unchanged by this chat)
- Queue: open 88, parked 141 (132 at the 12-05 shift close), review 1, waiting on the owner 2, done 310.
- K184 / PR #400 (38 lines, router/engines.py) in review since 12-06 21:07Z: the tier holds it (person-merged path).
- Antigravity (12-05 to 12-08) landed PRs #391-#413 as the owner; tests.yml on main green (push run 47968940947).
  Done: K126, K147, K178, K180, Q85 (do not adopt), P26b (fails, recorded honestly), P26d. Parked as superseded:
  K182, K183, R134.

## Spend
No paid API. Claude: this chat only.

## Antigravity work checked for regressions (owner asked, 19:55Z)
- PRs #391-#413 (20): nearly all additions; no workflow file touched, so no clash with PR #415.
- runner/run.py (#396, -62 lines) is a refactor: F052, F053, Q56 jailed compile, unexpected-files, marginal_problem,
  ratio_flag and above_floor checks all still on main; runner tests 35 pass, router tests 60 pass (local, main c394b14).
- runner/jail.py (#402): adds an optional per-call `limits`; defaults unchanged, only the Lean phase-1 call raises RLIMIT_AS.
- worker/generate.py, split.py (#409): order core-area items first and skip blocked items; split covers tasks/, store/.
- staged.py (#408): adaptive bet size is opt-in (`adaptive=False` default), old behaviour unchanged.
- **Stale: K184 / PR #400.** #407 already put `worker_guard` in router/engines.py (before any request, in call,
  compat_call, anthropic_call; 8 sourced DECLARED_LIMITS). #400 adds a duplicate guard over an empty table. Proposed:
  close #400, K184 decide_done with that evidence. Not done: auto mode wants the owner's explicit yes.

## Later in the chat (20:15-21:10Z)
- #415 merged by the owner; worker chains on its own again (runs 48153582148, 48155691180, 48157769854 started by the bot).
- PR #417 (shift_brief: REST fallback for open PRs; "unavailable", never "none"): 2 new tests fail on old code, pass on new;
  CI green. Merge blocked for Claude by auto mode: owner merges.
- PR #418 (AGENTS.md: 4 concrete context rules; finishes Antigravity Package 1): CI green; owner-merged path.
  Spend figures in it recomputed from PR #259's CSV and match ($6.45 of $9.01 = 71.5% 5-min cache writes; 80.4% on 11-25).
- P34 next step found: no workflow has both a model key and Lean. Path with no workflow change: a
  router/review/<dir>/probe.py run via decisions-probe.yml `review:<dir>` writes proofs (prompt text out, proof text in),
  proofs committed frozen, then an experiment checks them through K147's jailed SafeVerify checker. Best free prover
  found is Leanstral 1.5 (Mistral free API, Apache-2.0; Mistral reports miniF2F saturated) and needs MISTRAL_API_KEY,
  an owner-only credential the Forge lacks (P34 notes). Not built yet.
- Model tracking (owner's question): models-rank.yml scans 781 models daily (196 reachable by our keys) but force-pushes
  one snapshot, so new / removed / free-to-paid changes are never detected; facts/register.json watches 21 hand-picked
  models; worker model choices are constants. Overlapping open items: P20, P20f, P31, P32, P40. NVIDIA (2026-12-01):
  Nemotron 4 Super announced for early 2027 (not out); Nemotron 3.5 Decision (8B, routing/classification) due mid-December.

## 21:10-23:00Z: P11, unrun tests, free hardware, Kaggle lane
- #417 and #418 merged by the owner (Package 1 complete).
- **P11 closed** by its own first test (PR #309, 2026-12-02; one query, 0.45 s), via queue_ops decide_done. Its debt
  moved to new follow-up **P44** (batch B9 with P25). Unblocks P19 (distillation) and, with their other blockers,
  P6, P12, P13, P15, P16.
- **PR #419**: 8 of 40 tracked test files (33 tests) ran in no workflow; all pass. tests.yml now runs them (numpy ones
  one process each: `tasks/` and `transfer/tasks.py` collide as module `tasks`), and tests/test_workflows.py
  `TestEveryTestFileRuns` fails on any unrun test file (control: fails on main listing exactly the 8). Owner merges.
  Correction to an earlier chat claim: router/workers/test_workers.py does run (imported by router/test_router.py).
- **Mistral:** free API plan gone (2026-10-12 pricing change); hosted Leanstral 1.5 deprecated 2026-08-02. Not paid.
- **Free hardware survey** (sources in kaggle/README.md): Kaggle ~30 GPU-h/week T4 x2, 12 h headless sessions, API;
  Modal $30/month with a card; Oracle Always Free now 2 OCPU / 12 GB ARM (halved 2026-06-15); HF ZeroGPU 5 min/day free;
  Lightning free credits now one-time; Colab free not for automation; SageMaker Studio Lab closed to new users.
  Kaggle key already works (keys-probe run 47499507138).
- **PR #420** (on #419): kaggle.yml + kaggle/run.py GPU lane (dry run default; key only in the run job; zizmor clean)
  and job prover_timing (Goedel-Prover-V2-8B, 5 fixed dev statements). Found: kaggle==2.2.5 needs six undeclared.
  Owner merges; then dispatch dry=1, then dry=0. P34 note carries the decision rule (under ~6 min per full attempt).
- Independent review of #419/#420 running (separate agent); its findings to be applied or rejected with evidence.

Open, in order: owner merges #419 then #420; kaggle dry run; prover_timing run; check its proofs with K147; P19 now
unblocked; model-tracking item (owner's idea) not yet filed.

## Independent review of #419/#420 (separate agent), applied 22:40-23:30Z
- #419 merged by the owner. The review found its guard had false negatives (comments, any `cd`, bare imports, unimported
  new classes): **PR #421** tightens it; controls: fails on all four evasions, lists exactly the 8 files on pre-#419
  tests.yml, passes on main.
- **#420 reworked** (commit ceac353): status parsed from the CLI's KernelWorkerStatus enum (the kernel id or a 503 no
  longer decides; old logic was wrong on both controls); 'Kernel push error' (exit 0) ends the run; live only with
  dry=0; CLI in a venv (python3.12 refuses pip --user, reproduced); key in one step; PAUSE read from main; record
  commits once then retries push; file cap; free CPU probe job `hello`; prover job: __main__ guard, vLLM in its own
  venv and process, transformers-5-safe tokenizing, results saved after every step, versions recorded, transformers
  baseline capped at 2 attempts to fit 7200 s; run.py renamed lane.py. 14 tests; zizmor clean.
- **K189** filed (batch B3 with Q66): experiment.yml's record retry loop has the same never-retries bug.
- Seen: the worker's splitter cut P44 into K187 (in progress) and K188 within the hour: the loop is taking new work.

Open, in order: owner merges #420 and #421; dispatch kaggle.yml job=hello accelerator=none dry=0 (free probe); then
job=prover_timing dry=0; check its proofs with K147; P19 unblocked; model-tracking item not yet filed.

## First live runs of the Kaggle lane (23:00Z)
- #420 merged by the owner. Dry run (kaggle.yml run 48179446809): success, same 5 statements, record skipped.
- Free CPU probe (job=hello accelerator=none dry=0, run 48179564134): push_failed in seconds, recorded. Kaggle refused
  the stored legacy key (both secrets set). keys-probe's 2026-12-05 "200" never proved it: anonymous endpoint, no
  control (queued as K190). **PR #424**: kaggle.yml also passes KAGGLE_API_TOKEN (tried first by kaggle 2.2.5);
  lane.py keeps the head of push errors. Owner: create the token at kaggle.com/settings/api, save as repo secret
  KAGGLE_API_TOKEN, phone-verify the Kaggle account; then rerun the hello probe, then prover_timing.

## 2026-12-09: Kaggle lane live; first self-hosted prover numbers
- PRs #424 and #432 merged. #432: the KAGGLE_API_KEY secret is a new-style token (37 chars), accepted only on the
  token path; lane.py now tries the key as a token, then legacy, and records the credential's shape (never its value).
- Free CPU probe hello (run 48214614431): complete in ~1 min. Kaggle image: python 3.13.18, transformers 5.20.2,
  no vllm. Saved: router-runs kaggle/hello/48214614431/.
- prover_timing (run 48214872850, T4 x2, 41 min wall): vLLM failed to start (venv ensurepip, fixed in **PR #435** with
  uv). transformers sequential 6.0-6.8 tok/s, load 119 s; amc12a_2019_p21 full proof attempt at 6,068 tokens / 895 s;
  the other hit the 8,192 cap. P34 rule (under ~6 min per full attempt): sequential transformers fails (~85 min per
  32K attempt). Open: vLLM batched needs ~90 tok/s aggregate.
- **PR #434**: experiments/minif2f_lean_goedel1.py checks the frozen outputs with the K147 checker (rule fixed first).
- Modal: owner added a secret named modal_api_token; Modal needs MODAL_TOKEN_ID + MODAL_TOKEN_SECRET (Modal docs).

Open, in order: owner merges #434 and #435; dispatch experiment minif2f_lean_goedel1; rerun prover_timing for the
vLLM number; Modal secrets; P19 unblocked; model-tracking item not yet filed; K190 (keys-probe proof).
- 2026-12-09 06:50Z: #434 merged; experiment minif2f_lean_goedel1 (run 48240895755): **fails**, controls right. The one
  complete Goedel proof (amc12a_2019_p21) scored 0 in 3.95 s; cause unrecorded (score() keeps no compiler message).
  Hypothesis: Lean/Mathlib version mismatch; next: probe() the same proof for stderr_tail. #435 and #436 merged; vLLM
  rerun 48241052520 running; Modal dry run OK (48242777718), live probe failed on my `-w` placement (48242834876),
  fixed in **PR #437**.
- 2026-12-09 08:40Z: **PR #438** (experiment minif2f_lean_goedel1_diag: compile the rejected Goedel proof with phase 1's
  command, record Lean's errors; rule fixed first) CI green, owner merges, then dispatch experiment.yml. PR #437 open.
  vLLM rerun 48241052520: **no result**. lane.py gave up at 8414 s (exit 3), kernel still RUNNING past its 7200 s `-t`
  limit; nothing saved. Likely cause: the transformers baseline after vLLM has no time cap. **PR #439** (owner-guarded:
  kaggle.yml) adds `fetch=1`: no push, poll the existing kernel, save its output, no GPU quota. Reviewed by a separate
  agent, 4 findings applied. After merge: `kaggle.yml job=prover_timing dry=0 fetch=1`. Follow-up to file: give the
  transformers baseline a time budget. Lesson: this checkout's fetch refspec is main only, so `origin/pilot/...` goes
  stale; fetch it with an explicit refspec before any reset.
- 2026-12-09 08:45Z: #437 merged; **Modal lane works end to end**: modal.yml job=hello dry=0 (run 48263408937) ran
  probe() on Modal (python 3.12.16, gVisor, 17 CPUs) and saved router-runs/modal/hello/48263408937/result.json.
  Next on Modal, by data: a GPU timing job for P34 if the Kaggle fetch (PR #439) leaves the vLLM number open.
- 2026-12-09 08:50Z: #438 and #439 merged. **goedel1_diag holds** (run 48263618544): the Goedel proof fails to compile
  under Lean 4.27, 5 errors: `Real.sqrt_eq_iff_sq_eq` unknown (x2) and a parse error on the old `∑ k in s` syntax (now
  `∑ k ∈ s`), which is also version drift; the other two follow from it. The 0 is a Lean/Mathlib version mismatch, not a
  wrong proof. Untested: does it pass on the model's own version. Next, by cost: syntax/rename shim before scoring, or
  a pinned older-Mathlib checker. Kaggle fetch dispatched: kaggle.yml prover_timing fetch=1, run 48263621712.
- 2026-12-09 09:15Z: **Kaggle fetch worked** (run 48263621712, no push, no GPU quota): the 48241052520 kernel had
  completed. vLLM 0.35.0 on T4 x2 (fp16, TP=2, eager): batch of 5 at cap 8192 = 23,122 tokens in 686.5 s,
  **33.7 tok/s aggregate**; 4 stopped, 1 hit the cap; 4/5 look like proofs. transformers 5.8-6.0 tok/s.
  **P34 rule fails as measured**: a 32K attempt costs about 16 min vs the 6-min bar (2.7x). Unmeasured: bigger batches
  (this one was tail-bound by one 8,192-token request) and CUDA graphs. Cheapest next test if wanted: 32-64 statements,
  no transformers baseline (which also removes the uncapped step that overran the poll).
- 2026-12-09 10:15Z (owner: "surely more work across the board"; wire MCPs, tools and hardware together; Kaggle is a
  source of competitions, datasets and code too). Opened, each reviewed by a separate agent, findings applied:
  **#444** experiment minif2f_lean_goedel2_shim (P34; experiments only), **#445** kaggle prover_batch (32 statements,
  vLLM only, rule >= 90 tok/s; dry run 48276543100 OK), **#446** connector latest_results/read_result (+ a path
  traversal fix that also closes the same hole in read_note on main), **#447** K190 keys-probe ok = proven,
  **#448** Q83 scrub keys from bench uploads. Owner merges #445-#448 (workflow or kaggle paths); #444 tier or owner.
  After merges: dispatch goedel2_shim; kaggle.yml job=prover_batch dry=0; connector-deploy; keys-probe once.
  P40 noted: owner's Kaggle-as-source point and the measured lanes; cheapest test proposed (CPU-only Kaggle metadata
  job). P16 is still owner-hold: the Kaggle point may be the owner's go; asked, not assumed.
- 2026-12-09 10:52Z: owner merged #444-#447. Dispatched: goedel2_shim (experiment run 48284849627), Kaggle
  prover_batch live (run 48284906811), connector-deploy (48285000744, OK: live latest_results answered via the GitHub
  API from Cloudflare, so the rate-limit hypothesis did not bite once; the %2e%2e path is refused live), keys-probe
  (48285004222). **K190 done**: proven 9 keys; unproven KAGGLE (public list; proven by use) and OPENML (control 412);
  refused FIREWORKS, VAST, VULTR (401: keys rejected) and SCALEWAY (403: permission set). #448 open (owner merges).
- 2026-12-09 11:05Z: #448 merged, **Q83 done**. **goedel2_shim fails** by its rule (run 48284849627; shim rescues 0 of 9,
  controls right) but holds the **first free-model proof that passes K147**: vLLM's mathd_numbertheory_458 (Kaggle run
  48263621712) scores 1 as written. Failures: simp/heartbeat timeout or the 60 s compile cap (amc12a_2019_p21), a
  renamed lemma outside a list (Nat.pow_le_pow_of_le_right), a wrong rfl proof; 2 sorry, 2 not extracted. Next: when
  prover_batch (run 48284906811) lands, freeze its 32 outputs and score them raw (goedel1 pattern, rule fixed first).
- 2026-12-09 11:35Z (owner: wants the whole Forge at zero human steps except money/credentials, and to know when/how
  often it needs him). Found: the Forge already self-merges via the worker App; the PRs waiting on the owner today
  were waiting on THIS chat's auto-mode, not the pipeline. The real human walls are only: (1) workflow/guard files
  (App token 403 on .github/workflows/*) — dominant; (2) credentials; (3) spend; (4) service signup verify (ToS).
  **PR #451**: autonomy_7d indicator (how often work stops on the owner, by wall + standing owner-waits). Real queue:
  7d 28 blocks (25 guard); 90d 200 (114 guard, 84 owner). The #1 unlock is granting the Forge App Workflows:write
  (owner-only). Next, worst-first: close the guard wall (App workflows:write or a self-merge path for workflow PRs
  behind the same tests), then free-first capability discovery with a "needs paid/needs credential/needs verify"
  signal surfaced to the owner. Agent identity partly exists already (forge-act, worker/ledger Apps, CHAT_OWNER_EMAIL).
- 2026-12-09 12:50Z: #450 (Scaleway name), #451 (autonomy_7d) merged. **prover_batch run 48284906811**: 32 statements,
  vLLM 87.2 tok/s aggregate (install 69s, load 211s, wall 1634s; 9/32 hit cap; 26/32 look like proofs). P34 90-tok/s
  rule FAILS by 3%. 2.6x the batch-of-5. Levers untested: CUDA graphs (was eager), cap tuned to the tail, bigger batch.
  P34 now: free T4 self-host is at break-even cost and ~1 of 5 proofs verify as written (goedel2_shim 48284849627).
- 2026-12-10 (owner granted App Workflows:write). **PR #466** (owner merges: guard change): worker/workflow_guard.py
  = one tested owner-only policy, replacing tier.py's GUARD regex; secret-free + non-scoring workflows route to the
  Claude tier. Over all 54 workflows the self-mergeable set is **EMPTY** — every workflow holds a secret (credential
  boundary) or scores results (integrity). So the guard wall is NOT safely automatable; it stays owner by policy, not
  by the old 403. Second-agent security review applied (policy module self-guarded; head text pinned to reviewed head;
  local-action backstop documented). 43 tests pass. Reframe recorded on Q95: the irreducible human set = credentials,
  spend, signup-verify, secret/scoring CI. Next autonomy lever is P38 (startability: ~81/82 backlog items have no
  worker job inputs), which crosses no trust boundary. Awaiting owner on whether to take P38 next.
- 2026-12-10 P38 (owner: go, full effort). #466 merged earlier. **Startability root cause found and fixed**: 0 of 90 open
  items startable; splitter 0 candidates (44 in cooldown). From idle-job logs: 72% of splitter rejections are
  'file not allowed/missing/too long', half of those the sub-item naming its own test in files (code_job already makes
  the test editable). Pre-registered replay: 2 -> 15 passing, all 13 gained pass code_job. **PR #468** (split.py,
  not a guard; review approve). **PR #467** (tier.py guard, comment only): cites research for MERGE_MAX_LINES=80 (keep
  it; review F1 falls 15x above ~50 lines). Stub detector: rule failed (flags feedback_mode.py, a known moot stub from K119/K120), not
  shipped. Pass rate ~16% on experiment PRs is a capability problem (stubs/unsafe/logic bugs), reviewer mostly right.
  After #468 merges: clear split_tried on the 10 parents it unblocks; measure accepted sub-items from idle-job logs.
