<!-- recorded_by: Gemini Neon (Antigravity coordinator + controlled swarm, session 1846964a-446a-4c0d-8d48-88783b8ce87b) · when: 2026-12-06 05:24Z-07:20Z · kind: measured (runs, tests, raw artifacts cited) -->
# Handoff: Data-driven controlled swarm 2026-12-06

## Context & constraints
- Repo `main` started green at `3a7c2f75e` (`K163/K174: claim-control probe replays decide_claims with question-built controls (Q85) (#384)`).
- Progress indicator at start (`audit/periodic/indicators.py` `progress`): 79 closed in last 7 days, only **7 measured results (8.9%)**, 48 code, 22 cards, 2 other; 190 worker attempts / 96 failures (50.5%). Per `AGENTS.md`, measured results and high-unlock disjoint workstreams were prioritized.
- Push/merge returned HTTP 403 on this VM (repository not attached with write permissions to project resources); all 7 feature/result branches + this handoff branch are committed cleanly locally, cross-family reviewed, tested, and verified 0-overlap across all 9 branches (7 new + PR #385 + PR #389).
- **Author attribution (updated 2026-12-06):** all 7 branches (`#391`–`#397`) were authored by **Gemini Neon** (`author:gemini-neon`) in Antigravity (session `1846964a-446a-4c0d-8d48-88783b8ce87b`) with cross-family verifiers `gemini-4-hydrogen-medium`, `gemini-4-carbon-medium`, and `gemini-4-carbon-high` (recorded in `authors/` on `main`).
- No `origin: new` queue items were added (so no blind `review.yml` scope check was due).

## Ready-to-merge open PRs (verified against specs & green `unit` checks)
- **PR #385 (`K178`)** @ `1b85c4a6cb45eb62010243c61f0552a31ed5bc20` (`runner/strace_set.py`, `runner/test_runner.py`, +24 lines, `unit` pass run `47579730223`): **MERGE_AS_IS**.
- **PR #389 (`K180`)** @ `d256adb82ac143592e4f100f05e72708df332be1` (`router/engines.py`, `router/test_router.py`, +33 lines, `unit` pass run `47603101462`): **MERGE_AS_IS**.
- **Escalated `R134`** (literature card for `K180`): **PARK/CLOSE** once PR #389 merges.

## Measured results (4)
1. **Q85 / K163+K174 claim-control probe** (`decisions-probe.yml` run `47578717354`, artifact `decisions/claim-control/requests.jsonl`):
   - 54 requests: `drop_ok` 54/54 (100%), `keep_ok` 46/54 (85.2%), 8 failed (all single-claim `n=1` requests, keep-control `p_keep` in `[0.3264, 0.4694]`, 0 errors).
   - Pre-registered rule ("adopt the controls only if they hold on every request; else record which failed"): **DO NOT ADOPT**; recorded on `results/q85-p28-2026-12-06`.
2. **P28 ERNIE 5.5 pilot** (`bench6-env.yml` run `47578953755`, artifacts `env-0`..`env-7`, `baidu/ernie-5.5-flash-preview:free`, cap 80, wall 2100 s):
   - 8/8 graded, 637 total calls, 0/8 ended by themselves (all `ending=call_cap`), 1/8 resolved (`vprusso__toqito-1484_interface`, 80 calls, 8604 diff_bytes, 688.2 s).
   - Pre-registered rule (`<= 2/8`): **record** that neither of bench-3's top two free models solves this set at these caps; next is an easier held-out sample, not a bigger budget. Recorded on `results/q85-p28-2026-12-06`.
3. **P26d Provenance invalidation cascade** (`experiments/provenance_cascade.py`, local `experiments/run_one.py` on full copied repo corpus: 21 facts, 76 cards, 365 nodes, 314 edges):
   - Pre-registered rule (`misses == 0` and `extras <= 1` on planted changed fact & refuted card claim): **`holds`** (`changed_fact`: misses=0, extras=1 [`doc:experiments/provenance_cascade.py` literally mentioning the planted id]; `refuted_claim`: misses=0, extras=0). Branch `feat/p26d-provenance` (`281f2eb4a`).
4. **P26b DriftMonitor on `origin/worker-runs:ledger/calls.jsonl`** (`experiments/model_drift.py`, 8,759 records across 19 UTC days `2026-11-18..2026-12-06`, days 1-2 baseline = 318 calls, days 3+ eval = 8,441 calls):
   - Pre-registered rule (flag NIM `openai/gpt-oss-120b` HTTP 410 retirement and `<= 1` false flag): **`fails`** honestly — `nvidia|openai/gpt-oss-120b` had 0 calls on days 1-2 (`no_baseline`, all 10 `410`s on days 3+), and 2 (>1) baselined models (`groq|openai/gpt-oss-120b` 2.31x med latency; `nvidia|nvidia/nemotron-3-ultra-550b-a55b` 2.57x med latency) flagged on workload latency shift while ok-rates stayed high (`0.993`, `0.926`). Do not adopt days-1-2 baseline drift for P20f; use explicit HTTP status/410 health checks + workload-normalized latency. Branch `feat/p26b-drift-monitor` (`6dfad065c`).

## Local branches ready to push & open PRs (all 0-overlap, cross-family reviewed & green)
1. `results/q85-p28-2026-12-06` (`6efb8c9dc`) — Q85 + P28 result records & `README.md`
2. `feat/k147-safeverify` (`54b94b79e`) — K147 SafeVerify Lean 4 checker (`GasStationManager/SafeVerify@b291b588`), unlocks `P34`; 75/75 `experiments/test_experiments.py` pass; dispatch `experiment.yml` with `minif2f_lean_safeverify` once pushed
3. `feat/p11-store-ingest` (`240f8f307`) — P11 store widening (`ledger_entries`, `forecasts`, `research_cards`, `edges`), unlocks 6 items; 19/19 `store/test_store.py` pass
4. `feat/p20a-worker-cards` (`f3efafc23`) — P20a sourced worker cards + Wilson CIs + K180-compatible `check_request` (`router/workers/`), unlocks 4 items; 14/14 `router/workers/test_workers.py` pass
5. `feat/p26d-provenance` (`281f2eb4a`) — P26d provenance graph + `invalidate_cascade` + experiment; 14/14 `facts/test_check.py` pass
6. `feat/k126-framework-lane` (`f97f49452`) — K126 `lane=framework` in `runner/run.py` + `CONTRACT.md` + `experiments/lane_framework.py` (with `MASK_NAMES` `/dev/null` masking, `realpath` overlap guards, `METER_C` `dup2(devnull, 2)` + unconditional seccomp), advances `P3` (unlocks 3); 9/9 + 34/34 + 37/37 pass
7. `feat/p26b-drift-monitor` (`6dfad065c`) — P26b `DriftMonitor` experiment (honest `fails` verdict); 10/10 `experiments/test_model_drift.py` pass

## Independent review catches fixed before completion
- `verifier-w2` (`gemini-4-hydrogen-medium`) caught blocking `KeyError: 'plan'` in `store/build.py:232` (fixed in `240f8f307`).
- `verifier-w3` (`gemini-4-carbon-medium`) caught: (a) inverted K180 `fits_context` boolean polarity + caller default `max_tokens` conflated with hard `max_output_tokens` in `router/workers/cards.py` (fixed in `f3efafc23`); (b) regex false positives (`000/day`, `keep/drop`, model slugs) + empty synthetic toy dir in `facts/provenance.py` / `experiments/provenance_cascade.py` (fixed in `281f2eb4a`).
- `verifier-k126` (`gemini-4-carbon-high`) caught: (a) unmasked `optdigits`/`digits.csv.gz` test-set leak inside `/fw` + unresolved `--framework-dir` path validation; (b) uncapped `stderr` pipe DoS & optional seccomp in `METER_C`; (c) silent missing `weights.bin` acceptance; (d) missing `experiment.yml` `bwrap`/`valgrind`/`numpy` setup & `fails` vs `invalid` in `experiments/lane_framework.py` (all fixed in `f97f49452`).

## Next after pushing & merging
1. Merge PR #385 (`K178`) and PR #389 (`K180`), then open & merge the 7 branches above (zero merge conflicts between any of them).
2. Dispatch `experiment.yml` for `minif2f_lean_safeverify` (K147 live Lean 4.27 test), `lane_framework` (K126 live `bwrap` test), `provenance_cascade` (P26d CI record), and `model_drift` (P26b CI record).
3. Update `queue.json` via `worker/queue_ops.py` on `pilot/lgn-20261115`: close `K178`, `K180`, `Q85`, `P26d`, `P26b` (honest fail), park `R134`, advance `P28`, `P11`, `P20a`, `K147`, `K126`.
4. Follow-up wire-up after PR #389 + `feat/p20a-worker-cards` land: wire `router/workers/cards.py` + `fits_context` into `router/engines.py:call()` and add `router/workers/test_workers.py`, `runner/test_framework_lane.py`, `experiments/test_model_drift.py` to `.github/workflows/tests.yml` (owner guard-merge).
