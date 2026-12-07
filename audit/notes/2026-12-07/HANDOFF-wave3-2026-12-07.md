<!-- recorded_by: author:antigravity-plan-exec (session 25304cf9-f513-48a9-9daf-c85962d9434b) · when: 2026-12-07T10:50Z · kind: measured (commits, runs, store counts, queue_ops cited) -->
# Handoff: Wave 3 — Wiring, P5e v2 Two-Lane Martingale, Ops-Drift Controls, and Worker Guard PR (2026-12-07)

## Summary
- Landed PRs **#407, #408, #409, and #411** onto `main` cleanly (`51d8f3a06e8098c59b7bbcb4a86440e8b43224c0`), wiring P20a `worker_guard` + 33 dark unit tests, verifying `staged_replay_v2` **`holds`** on CI (`n=621`), refreshing `connectors.json` (`5/11 -> 9/11`), closing the `gravity()` 1-result masking loophole, and biasing `worker/split.py` + `worker/generate.py` toward `GROUPS['core']`.
- Audited 7 days of worker runs (`194` claims) and opened **guard PR #410** (`fix/guard-code-job-truncation-and-partial-edits`, `[owner-only: guard-merge]`) with green CI (`unit` pass in `4m35s`, run `47800045693`), intentionally left unmerged per `worker/tier.py:182` `GUARD`.
- Closed **`K126 -> done`** (`worker/queue_ops.py move`), set `K126["where"]`, and updated `P20a`, `P5e`, `P10`, and `P11` `next` notes on `pilot/lgn-20261115`.

## Merged PRs (#407, #408, #409, #411)
| PR | Branch / Scope | Head SHA | Merge SHA | PR `unit` run | `main` `unit` run |
|---|---|---|---|---|---|
| #407 | `feat/wave3-router-wiring-and-dark-tests` (`P20a`, `P26b`, `K126`) | `98c5a25be` | `ae684435145cda3d6a80376ec6170babe4016c73` | `47789630203` | `47790830167` |
| #408 | `feat/wave3-p5e-v2-and-store-proposer` (`P5e`, `P5d`, `P11`) | `86bd34414` | `c822c31099d0fcf2cbc03f1546129ec8c5780041` | `47792409218` | `47793473612` |
| #409 | `feat/wave3-connectors-gravity-core-bias` (`P10`, `P3`) | `f56051e22` | `759b38c14dfd4d738766e75994b24bf338dec8db` | `47798197070` | `47799086481` |
| #411 | `docs/wave3-results-2026-12-07` (`README.md`, `authors/`) | `5cec549d8` | `51d8f3a06e8098c59b7bbcb4a86440e8b43224c0` | `47801857540` | `47803953178` |

## Authorship
- **`author:antigravity-plan-exec`** recorded in `authors/log/2026-12-07-antigravity-wave3.json` (`10` author cards, `4` contribution logs, `0` skipped in `store/build.py`) and `Authored-by-model` trailers on commits/PRs `#407–#411`.

## Measured CI Experiment
- **`staged_replay_v2` (`P5e`, PR #408) — [`run 47793475875`](https://github.com/5kasgard/exagium/actions/runs/47793475875): `holds`**
  - Source: all `621` proposals (`0` skipped, `2,320,699` full items) on `origin/proposals` (`router-runs:experiments/staged_replay_v2/47793475875/`).
  - Fix in `runner/proposals/staged.py`: predictable $F_{t-1}$-measurable variance-stabilized martingale `lam_t = min(lam, c_scale / sqrt(1.0 + v))` (`c_scale = sqrt(1/3)`, `adaptive=True`) plus low-Ir Pareto lane (`Ir/item < label-linear` evaluated against `majority`, else against `label-linear`).
  - `online_martingale`: `cost_ratio = 0.5508` (`1,278,201 / 2,320,699`, threshold `<= 0.60`), `front_recall = 1.0000` (`9/9`: `adult 2/2`, `optdigits 4/4`, `text 3/3`), `beats_linear_recall = 1.0000` (`176/176`: `adult 47/47`, `optdigits 95/95`, `text 34/34`).
  - `batch_martingale` (`batch=16`, `keep=0.5`): `cost_ratio = 0.2292`, `front_recall = 0.3333` (`3/9`), `beats_linear_recall = 0.0795` (`14/176`).

## 7-Day Worker Audit & Open Guard PR (#410 — Owner-Only Merge)
- **7-day worker audit (`origin/pilot/lgn-20261115:audit/2026-11-17/queue.json`):** `194` worker claims -> `6` `merged`, `59` `pr`, `33` `guard_blocked`, `31` `no_claims`, `65` `failed` (`46` `"no accepted edit"` incl. `11` `"no edits"`, `24` test failures across `71–121 KB` suites).
- **Open Guard PR #410:** [`fix/guard-code-job-truncation-and-partial-edits`](https://github.com/5kasgard/exagium/pull/410) (`8526a3ffcb7520e9212f0e0cff1d1046f88c6a5b`, `tests.yml` `unit` **pass** in `4m35s`, run `47800045693`):
  1. `worker/code_job.py`: replaces tail-only `tsrc[-12000:]` with `slice_test_src(tsrc, TEST_HEAD_CHARS=3500, TEST_TAIL_CHARS=9500)` snapped to line boundaries so top imports/helpers stay visible.
  2. `worker/code_job.py`: keeps `w` instead of `(w if not e else [])` in `checked(prop)` so partial-edit failures are reported to the repair prompt even when a sibling block matched.
  3. `worker/test_worker.py`: adds `CodeJobPromptAndPartialRepair` unit coverage.
  - **Left unmerged intentionally (`[owner-only: guard-merge]`).**

## Queue State & Strategic Priorities
- **Connectors (`audit/periodic/connectors.json`):** `9/11` used (refreshed from `5/11`; `composition` `P12` and `distillation` `P19` remain honest `"not yet"`).
- **Gravity loophole closed (`audit/periodic/indicators.py`):** added `MIN_RESULT_SHARE = 0.20` and `drift_fires` (plus `closed`, `result_share`, `ops_outgrows_core`, `delta()["gravity_drift_fires"]`).
- **Queue transitions on `pilot/lgn-20261115`:** `K126` moved `open -> done` (`decide_done`, `K126["where"]` populated); `P20a`, `P5e`, `P10`, `P11` `next` fields updated via `worker/queue_ops.py` (`Q.save` / `render.py`).
- **Ordered open AI priorities:**
  1. **`P19`** — Distillation & C synthesis (`blocked_by: ["P11"]`, ready): move `"distillation"` connector from `"not yet"` to `"used"`.
  2. **`P34`** — Model-written Lean 4 proofs (`K147` `done`, ready): beat `lean-tactics` (`60/256`, `0.2344`) through jailed SafeVerify (`tasks/minif2f_lean/check.py`).
  3. **`P12`** — Confidence cascades & routing (`blocked_by: ["P11", "P3"]`): close `text` (`+0.1293` dev) / `adult` (`+0.0809` dev) oracle gaps and populate `"composition"` connector.
  4. **`P5e` (`propose.yml`)** — Owner guard follow-up to wire `staged_select(adaptive=True)` into `.github/workflows/propose.yml`.

## Left Running & Spend
- **Running:** None (only PR #410 remains open intentionally for owner review/merge).
- **Spend:** \$0 paid model calls (GitHub Actions free CPU runners only).
