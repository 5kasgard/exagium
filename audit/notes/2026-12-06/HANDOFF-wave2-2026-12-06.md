<!-- recorded_by: author:antigravity-plan-exec (session 25304cf9-f513-48a9-9daf-c85962d9434b) · when: 2026-12-07T05:14Z · kind: measured (commits, runs, store counts, queue_ops cited) -->
# Handoff: Wave 2 — Attribution, P5e Replay, K147 SafeVerify Holds, and Strategic Debt Diagnosis (2026-12-06..07)

## Summary
- Landed PRs **#401–#406** onto `main`, ending green at `fede90f536b3a614a81bb55d91ee994875a05f0a` ([`tests.yml` run `47753486391`](https://github.com/5kasgard/exagium/actions/runs/47753486391)).
- Closed and parked conflicting worker PRs **#398** (`K182`) and **#399** (`K183`), built and ran **`P5e`** (`staged_replay` -> honest **`fails`**, revealing Kelly over-betting at `lam=0.5`), diagnosed and fixed two separate failure modes in **`K147`** (`RLIMIT_AS=8 GiB` in `#402`, and upstream `SafeVerify@b291b588`'s `4× importModules` heap-relocation OOM in `#405` via `#404` serialization), verified **`K147` `holds`** live on CI ([`run 47746452094`](https://github.com/5kasgard/exagium/actions/runs/47746452094)), and closed `K147 -> done` (unblocking **`P34`**).

## Merged PRs (#401–#406)
| PR | Branch / Item | Head SHA | Merge SHA | `unit` run ID |
|---|---|---|---|---|
| #401 | `feat/author-cards-store` (`P11`, `authors/`) | `29551ecfa` | `98bb7058eb1b2a90c0cc75df5ff4446d8d149bcf` | `47702937873` |
| #402 | `fix/k147-lean-rlimit` (`K147`) | `9125e68e4` | `c7945c3e7a9e5c877ca2e096eec34ddfe98c15e6` | `47702941890` |
| #403 | `feat/p5e-staged-replay` (`P5e`) | `200df7cd0` | `91997fff41d12ffd48d7b70ca853d5681834ae7b` | `47703947008` |
| #404 | `fix/k147-phase2-memory` (`K147`) | `9b6f5ba0c` | `85a8cd9725264376856682145ac60b64284523f9` | `47711097640` |
| #405 | `fix/k147-safeverify-dedup-imports` (`K147`) | `a206d11a1` | `1c6a599263d1ad62943ce49cdeb46a4ea54d2106` | `47746073124` |
| #406 | `docs/wave2-results-2026-12-06` (`README.md`, `authors/`) | `1115ccae1` | `fede90f536b3a614a81bb55d91ee994875a05f0a` | `47753106795` |

## Attribution (`authors/` + `store/`)
- Added `authors/README.md`, 10 sourced model/agent cards under `authors/cards/*.json`, 3 structured session logs under `authors/log/*.json`, and `author_cards` / `contributions` / `edges` ingestion in `store/build.py` and `store/query.py` (`23/23` `store/test_store.py` pass; `claims_without_evidence('.') == 10`).
- **Gemini Neon (`author:gemini-neon`)** and cross-family verifiers (`gemini-4-hydrogen-medium`, `gemini-4-carbon-medium`, `gemini-4-carbon-high`) are attributed across `authors/log/2026-12-06-gemini-neon-swarm.json`, `audit/notes/2026-12-06/HANDOFF-swarm-2026-12-06.md`, and `README.md` for PRs **#391–#397**.
- **`author:antigravity-plan-exec`** is recorded in `authors/cards/antigravity-plan-exec.json` (`"model": null` honestly until user specifies model ID) and `authors/log/2026-12-06-antigravity-{land,wave2}.json`, plus `Authored-by-model` commit/PR trailers on `#401–#406`.

## Measured CI Experiments
1. **`staged_replay` (`P5e`, PR `#403`) — [`run 47704846855`](https://github.com/5kasgard/exagium/actions/runs/47704846855): `fails` (honest)**
   - Replayed all `558` proposals with `peritem.json` (`2,090,855` full evals, `9` Pareto-front winners, `159` `beats_linear` winners) through `runner/proposals/staged.py` (`folds=[n//8, n//4, n//2, n]`, `lam=0.5`, `cut=0.1`):
     - `batch_halving` (`keep=0.5`): `cost_ratio=0.0719`, `front_recall=0.1111` (`1/9`), `beats_linear_recall=0.1572` (`25/159`).
     - `online_evalue` (`keep=1.0`): `cost_ratio=0.1232`, `front_recall=0.5556` (`5/9`: `text 3/3`, `optdigits 2/5`, `adult 0/1`), `beats_linear_recall=0.6478` (`103/159`: `optdigits 87/87`, `text 16/29`, `adult 0/43`).
   - **Root mathematical cause (`staged.py`):** at `lam=0.5`, Kelly log-growth `lambda*(p_+ - p_-) - 0.5*lambda^2*(p_+ + p_-)` turns negative on `adult` (`0/43` recalled) because item disagreement rate (`~0.08`) exceeds `2*(p_+ - p_-)/lam`. In addition, gating solely against `label-linear` rejects valid Pareto-front models that trade small accuracy for large instruction reductions (`3/5` missed on `optdigits`). Next: task-adaptive `lam <= 0.05` + low-Ir Pareto lane before wiring `staged.py` into `propose.yml`.
2. **`minif2f_lean_safeverify` (`K147`, PRs `#392/#402/#404/#405`) — [`run 47746452094`](https://github.com/5kasgard/exagium/actions/runs/47746452094): `holds` (unlocks `P34`)**
   - Diagnosed two failures prior to success:
     1. Run `47639247637` (`invalid`): `runner/jail.py` `RLIMIT_AS=8 GiB` aborted `phase1` Lean while `mmap`ping `9.5 GiB` Mathlib `.olean`s -> fixed by `LEAN_LIMITS` `as_bytes=64 GiB` in `#402`.
     2. Runs `47705084479` & `47711536989` (runner VM killed at `6m02s` / `6m09s` on control `shipped_66`): upstream `GasStationManager/SafeVerify@b291b588` (commit `4ccc833c`) called `importModules` 4 separate times per process without freeing compacted regions, forcing calls 2–4 to relocate `~28.5 GiB` into dirty anonymous heap. Deduplicating to 1× shared base `Environment` (`dedup_safeverify_imports` in `tasks/minif2f_lean/lean_source.py`, `#405`) cut `import Lean` peak RSS **5.44×** (`5,934.4 MiB -> 1,091.6 MiB`) and wall time **27.2×** (`33.97 s -> 1.25 s`).
   - Live CI result (`47746452094`, `49.5 min`, `build_min=4.65`): all **13/13** controls/spoofs/tampers exact (`shipped_66` `46,480` B, `shipped_302=1`, all 11 negative controls/spoofs/tampers `0`), `markers={'spoof_fd1_exit':'ran', 'spoof_admit':'ran', 'spoof_net':'blocked'}`, `lean-sorry`: `0/256`, `lean-tactics`: `60/256` (`0.2344`, `9.96 s/item`).

## Complexity & Meta-Ops Debt Diagnosis (Measured 2026-12-06..07)
- **Code/workflow LOC (`43,095` total):** `worker/` (`7,443`, `17.3%`) + `router/` (`5,971`, `13.9%`) + `.github/workflows/` (`5,110`, `11.9%`) + `fabric/` (`1,716`, `4.0%`) + `audit/` (`569`, `1.3%`) = **`20,809` lines (`48.3%`)** in meta-orchestration, vs `tasks/` (`1,066`, `2.5%`), `store/` (`1,035`, `2.4%`), `counter/` (`1,011`, `2.3%`), `transfer/` (`925`, `2.1%`).
- **`progress_7d` (`audit/periodic/indicators.py`):** `194` worker attempts, `98` failed (`50.5%`), `31` empty research runs, only **`7 of 85` closures (`8.2%`)** were measured results. `queue.json` holds `88` open, `2` waiting on owner, `1` review, `309` done, `141` parked.
- **`connectors.json`:** still **`5 of 11`** used; core connectors (`distillation` `P19`, `composition` `P12`, `free proposer`, `knowledge store` evidence paths, `outside results as baselines`, `ledger results`) remain empty/not yet updated with measured parts.
- **Worker schema conflict (`#398`/`#399`):** both worker PRs diverged on field names (`attempt` vs `attempt_id`, neither written by `router/engines.py:141`) and conflicted on `router/workers/test_workers.py` -> both closed and `K182`/`K183` parked.

## Ordered Open AI Optimisation Priorities
1. **`P19` — Distillation & Code Synthesis (`blocked_by: ['P11']`, ready now):** convert top `store` / `runner` models (e.g. `label-gbdt`, `text` Kneser-Ney `0.4824` dev / `0.538` held-out vs `0.670` oracle ceiling, `adult` `0.866` vs `0.947` ceiling) into compact C inference (`infer.c`) and verify function + speed/Ir wins in `counter/`.
2. **`P34` — Model-Written Lean 4 Proofs (`K147` now `done`!):** beat `lean-tactics`' `60/256` dev (`0.2344`) using free/keyed models (`NIM` / `Groq` / small provers) scored end-to-end through `runner/run.py` + jailed SafeVerify (`check.py`).
3. **`P12` — Confidence Cascades & Routing (`blocked_by: ['P11', 'P3']`):** close `text` (`+0.1293` dev oracle gap) and `adult` (`+0.0809` dev oracle gap) via fast-stage acceptance (e.g., ultra-low-Ir lookup/n-gram first, escalated to expensive GBDT/KN only on low margin) rather than `K121` voting or `K122` unweighted kNN selection.
4. **`P5d`/`P5e` — Closed-Loop Proposer:** wire store failure-mode queries + task-adaptive `lam <= 0.05` + low-Ir Pareto preservation into `runner/proposals/` (`propose.yml` is owner-guard protected).

## Remaining Owner-Only Guard Items & Hygiene
- `.github/workflows/tests.yml`: add `router/workers/test_workers.py`, `runner/test_framework_lane.py`, and `experiments/test_model_drift.py`.
- `router/engines.py:call()`: wire `router/workers/cards.py` + `fits_context` (from merged PR #394).
- Existing guard findings F006/F033/F011/F009 on `.github/workflows/*` and open owner items `Q29`, `P16`.

## Left Running & Spend
- **Running:** None (all Wave 2 PRs merged, `minif2f_lean_safeverify` `47746452094` completed `holds`, `main` green at `fede90f53`).
- **Spend:** **$0** paid model calls (`GitHub Actions` free CPU runners only).
