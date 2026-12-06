<!-- recorded_by: Antigravity (land transfer pack 2026-12-06) · when: 2026-12-06 · kind: measured (runs, commits, router-runs cited) -->
# Handoff: Land Exagium Transfer Pack 2026-12-06

## Summary
Imported and verified the 2026-12-06 transfer bundle (`sha256 c00989a7387a89a5a8b46f3f251b7d3c17b7e244c4770e7c0a1d279b87ea7360`), pushed all 8 branches to `origin`, merged green PRs #385 and #389, opened and verified green CI on all 7 disjoint PRs (#391-#397), squash-merged all 7 onto `main`, verified `main` green (`3af2c444a78326e4babcf70dbebebd9f88a49996`), closed superseded PR #390, dispatched the 4 `experiment.yml` runs on `main`, and updated `pilot/lgn-20261115`.

## Merged PRs (9) — `main` green at `3af2c444a78326e4babcf70dbebebd9f88a49996` (`tests.yml` `unit` run `47638937230`)
| PR | Branch / Item | Head SHA | Merge SHA | `unit` run ID |
|---|---|---|---|---|
| #385 | `worker/K178-47579308126` (`K178`) | `1b85c4a6c` | `2e8b4ea92114a0e6e513830ec266b1e4cfcac28b` | `47579730223` |
| #389 | `worker/K180-47602909025` (`K180`) | `d256adb82` | `9154e6e86a476a7141837532e680e04f41732037` | `47603101462` |
| #391 | `results/q85-p28-2026-12-06` (`Q85`, `P28`) | `6efb8c9dc` | `f4023fbb4b82b9341da0c740700bf2698bf5cbf3` | `47638615516` |
| #392 | `feat/k147-safeverify` (`K147`) | `54b94b79e` | `7714c65eec4965eba8d32f68f91111600aacb36e` | `47638618987` |
| #393 | `feat/p11-store-ingest` (`P11`) | `240f8f307` | `3b5e99ecd4965fb2f72408bfad472df57fb9b118` | `47638620640` |
| #394 | `feat/p20a-worker-cards` (`P20a`) | `f3efafc23` | `243ae6262a5de25061d7425d378bbda47d69dcc6` | `47638624026` |
| #395 | `feat/p26d-provenance` (`P26d`) | `281f2eb4a` | `1655567677f727f345a9c50fdccefc605e366382` | `47638626488` |
| #396 | `feat/k126-framework-lane` (`K126`) | `f97f49452` | `c6248c6ef387307e056b5a9fb989a071e714f550` | `47638628203` |
| #397 | `feat/p26b-drift-monitor` (`P26b`) | `6dfad065c` | `3af2c444a78326e4babcf70dbebebd9f88a49996` | `47638631034` |

- Combined `main` local check of the 3 new test files not yet in `tests.yml` (`router/workers/test_workers.py`, `runner/test_framework_lane.py`, `experiments/test_model_drift.py`): **33/33 passed**.
- Closed superseded PR **#390** (`R134` research card for `K180`, replaced by merged PR #389).

## Dispatched `experiment.yml` runs on `main` (`3af2c444a`)
1. `provenance_cascade` — run [`47639229616`](https://github.com/5kasgard/exagium/actions/runs/47639229616): **`holds`** (`real_repo=(365 nodes, 314 edges, 21 facts, 76 cards)`, `changed_fact(misses=0, extras=1)`, `refuted_claim(misses=0, extras=0)`). Initial `record` job hit a concurrent `router-runs` push race with `model_drift` and succeeded on rerun (`router-runs:experiments/provenance_cascade/47639229616/`).
2. `model_drift` — run [`47639235696`](https://github.com/5kasgard/exagium/actions/runs/47639235696): **`fails`** honestly (`dates=19`, `baseline_n=318`, `eval_n=8509`; `nvidia|openai/gpt-oss-120b` had 0 calls on days 1-2; 2 baselined models `groq|openai/gpt-oss-120b` and `nvidia|nvidia/nemotron-3-ultra-550b-a55b` flagged on workload latency shift). Recorded at `router-runs:experiments/model_drift/47639235696/`.
3. `lane_framework` — run [`47639241774`](https://github.com/5kasgard/exagium/actions/runs/47639241774): **`holds`** (`jail_mode=bwrap`, `exit=0`, `stages=['import', 'fit', 'predict']`, `dev_accuracy=0.8344848764010441`, `runner_e2e` `ok=True`, `lane=framework`, `instructions=null`, `wall_s=0.6799`, `maxrss_kb=130444`). Recorded at `router-runs:experiments/lane_framework/47639241774/`.
4. `minif2f_lean_safeverify` — run [`47639247637`](https://github.com/5kasgard/exagium/actions/runs/47639247637): **`invalid`** (`build_min=3.98`, `safe_verify` built, `jail_mode=bwrap`, `lean-tactics` ran 256 dev items in 372.3 s, but phase-1 inside `bwrap` produced `olean=false`, `markers=null`, `0/256` proved on `shipped_66`/`302`/spoofs; `router-runs:experiments/minif2f_lean_safeverify/47639247637/`).

## Queue transitions (`worker/queue_ops.py` on `pilot/lgn-20261115`)
- **Closed / Parked:** `K178` (`confirm -> done`), `K180` (`confirm -> done`), `R134` (`park -> parked`), `Q85` (`decide_done -> done`), `P26d` (`decide_done -> done`), `P26b` (`decide_done -> done`, honest fail recorded).
- **Advanced (`status=open` with updated `next` + `note`):** `P28` (ERNIE 5.5 pilot recorded -> easier held-out sample), `P11` (store widening landed in PR #393), `P20a` (`router/workers/` landed in PR #394 + `K180` in PR #389), `K147` (SafeVerify checker landed in PR #392; CI run `47639247637` returned `invalid`, phase-1 `olean=false` inside `bwrap`), `K126` (`lane=framework` landed in PR #396; CI `bwrap` run `47639241774` `holds`).

## Remaining follow-up (owner guard-merge / next session)
1. Wire `router/workers/cards.py` + `fits_context` into `router/engines.py:call()` and add `router/workers/test_workers.py`, `runner/test_framework_lane.py`, and `experiments/test_model_drift.py` to `.github/workflows/tests.yml` (owner guard-merge).
2. Debug why K147 phase-1 `lean` failed inside `bwrap` on CI (`47639247637` produced `olean=false`, `markers=null`, `0/256` proved) and re-run `minif2f_lean_safeverify` (unblocking `P34`); close `K126` once `runner/test_framework_lane.py` is wired into `tests.yml`.
3. Spend: **$0** (GitHub Actions free CI runners only; 0 paid API calls).
