SHIFT-METRICS faults_found=4 faults_fixed=3 repeat_faults=1 held_prs_landed=4 claude_items_moved=0 prs_opened=#490,#491 result_runs=0 stopped_early=no

<!-- recorded_by: author:claude-opus-5-5 (session https://claude.ai/code/session_01DdaGfzS69CCDnWuT1Js3uL) · when: 2026-12-11T17:28:49Z · kind: generated (worker/closeout.py) -->
# Handoff: shift 2026-12-11 1720Z

## Summary
- Faults: propose chain stalled 8 h after a job-timeout cancel (cause fix PR #491, guard-merge); a changed fact (or-particle1-free delisted) failed worker run 48829653770 (fixed, #490); orphans K202/Q97 and an empty worker lane (K201, Q94 reopened under #488 with a fixed rule). Landed held PRs #474 #479 #480 #489.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #474 | K210 aim.py score (free worker) | `61c0e1d85` | `-` |
| #479 | K212 gpu_qualifies (free worker) | `a4b0b3880` | `-` |
| #480 | K213 GPU ladder and cost record (free worker) | `ea310cda7` | `-` |
| #489 | K222 shadow_sched due_times (free worker) | `50c2140b8` | `-` |
| #490 | facts: or-particle1-free is false | `326e58243` | `-` |
| #491 | owner-only: guard-merge — worker.yml restarts propose after a cancelled run | `open` | `-` |

## Next Priorities
- Owner merges #491 (guard path) so a timed-out propose run restarts itself
- Read K201/Q94 outcomes against the fixed rule

## Spend
- $0 paid API calls

## Faults (by script: shift_brief, backlog.py, Actions API, digest 2026-12-11, facts/status.json)
1. propose.yml: no success since 07:57Z (9.4 h at 17:21Z). Cause: run 48743623171's propose step hit its 45-min timeout (08:18-09:13Z); a timeout concludes as `cancelled`, and worker.yml's restart check (added after the 12-01 stall) matches only `failure` on a new commit or a stuck queued run. REPEAT of the 12-01 / 12-07 stall class: the earlier fix did not cover cancel. Cause fix: PR #491 (owner-only: guard-merge, worker.yml holds secrets), dry-run with gh stubbed. Restarted once by hand meanwhile (run 48835658339) because the fix waits on the owner. NOT counted as fixed.
2. Worker run 48829653770 failed its idle step: fact or-particle1-free changed (delisted again; own probe agreed). Fixed: #490 (value false; no caller uses the :free variant). Fixed.
3. Orphans K202, Q97 (parents K201, Q94 parked after guard_blocked on 12-10). 4. Worker lane 0 startable since 12:14Z while the claude lane held 70. Both addressed by reopening K201 and Q94 under #488's repair round with a fixed rule (in each item's next). After: orphans 0, worker lane 2 (backlog.py).

## Held PRs landed (diff read against the item spec; unit green on each head; 228 worker/test_worker + test_backlog tests OK on main + #480 + #489 combined)
#474 K210, #479 K212, #480 K213, #489 K222. None on a guard path (workflow_guard.CODE_GUARD).

## Not done
- Claude lane: no item taken (budget spent on faults and held PRs).
- Why propose step 48743623171 took >45 min (Nemotron NIM call): one occurrence; if it repeats, measure per-call latency before changing the timeout.
