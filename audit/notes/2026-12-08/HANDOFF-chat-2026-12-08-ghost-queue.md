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

## Fix
1. Now: cancel the 3 ghost runs (`POST /repos/5kasgard/exagium/actions/runs/{id}/cancel`, `force-cancel` if it stays
   queued), then dispatch worker.yml and propose.yml once. Not done in this chat: auto mode blocked the cancel pending
   the owner's explicit go-ahead.
2. Durable: in the idle, chain and propose-restart guards, count a queued run as busy only if it is younger than ~30 min
   (or has at least one job); otherwise cancel it and go on. worker.yml is a guarded path: a person-merged PR.

## Other state (unchanged by this chat)
- Queue: open 88, parked 141 (132 at the 12-05 shift close), review 1, waiting on the owner 2, done 310.
- K184 / PR #400 (38 lines, router/engines.py) in review since 12-06 21:07Z: the tier holds it (person-merged path).
- Antigravity (12-05 to 12-08) landed PRs #391-#413 as the owner; tests.yml on main green (push run 47968940947).
  Done: K126, K147, K178, K180, Q85 (do not adopt), P26b (fails, recorded honestly), P26d. Parked as superseded:
  K182, K183, R134.

## Spend
No paid API. Claude: this chat only.
