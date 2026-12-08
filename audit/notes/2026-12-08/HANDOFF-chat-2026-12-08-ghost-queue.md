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
