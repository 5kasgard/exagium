<!-- recorded_by: author:antigravity-plan-exec, author:antigravity-plan-exec (session 232f3655-b972-4407-bd42-1c9c214f40f7) · when: 2026-12-15T11:30:00Z · kind: generated (worker/closeout.py) -->
# Handoff: 2026-12-15-antigravity-plan-exec-close-feedback-loop

## Summary
- Closed core selection, provenance, and knowledge-store feedback breaks (PR #530 ee4b41ac5, unit run 49528112525): upgraded router/selector.py (<80 lines) with non-stationary decay/window counts and separated cost_factors (quota, USD, latency, tokens, compute) and wired it into live router/slots.py (chain, run, ROUTER_OUTCOMES_JSON); added stdlib worker/provenance.py (causal trace_item, triage_loops showing all 10 post-Dec-12 failed->failed pairs were 8 http_403 + 2 timeout_status_0, and selector_outcomes builder); added origin/router-runs verdict ingestion (40 verdicts, 0 skipped), structured forecast/actual ledger fields, and store/README.md fix in store/build.py & store/query.py; fed distilled_into/composed_of lineage back into runner/proposals/propose.py store_context(); fixed C slurp fseek/ftell checks and compose/test_compose.py ResourceWarnings; ran pre-registered experiments/selector_nonstationary_replay.py (run 49529215536): closed_loop_ok=True, coder 0.805x cap/0.785x USD at 0.5222 pass rate, reader 0.560x cap at 0.5900 pass rate, outage waste cut 94.8% (6.75 vs 129.00 calls, 36.7s vs 340.0s), honest pre-registered verdict 'fails' on recovery_primary_share=0.129 < 0.25 due to frozen partial-feedback staleness.

## PRs
| PR | Title | Merge SHA | `unit` run |
|---|---|---|---|
| #530 | feat(router,worker,store): close selection & lineage feedback loop | `ee4b41ac5` | `49528112525` |
| #531 | docs(router,store,worker): record close-feedback-loop results and author log | `f625c5b32` | `49530845940` |

## Measured Runs
- `selector_nonstationary_replay` (run `49529215536`): **fails (coder/reader savings & 94.8% outage waste cut hold; recovery_primary_share=0.129 < 0.25)** — live worker-runs (12,023 calls, 912 joined runs): closed_loop_ok=True; coder (n=517) 0.5222 pass (equal static), 0.03589 vs 0.04457 cap/p (0.805x), $0.00730 vs $0.00930 usd/p (0.785x); reader (n=100) 0.5900 pass (equal static), 0.06769 vs 0.12094 cap/p (0.560x); outage_stress wasted=6.75 vs stationary 129.00 calls (0.052x, 36.7s vs 340.0s), recovery_primary_share=0.129

## Next Priorities
- Add wall-clock stale-failure decay or periodic re-probe floor in router/selector.py and pass ROUTER_OUTCOMES_JSON in worker.yml (owner PR)
- Run runner.yml on label-kn-lut and test adult distillation (label-gbdt) or compose/ text cascade (label-kn-lut -> label-linear)
- Investigate openrouter_paid HTTP 403 key/credit status and prune stale remote branches (owner-only, 379 remote heads)

## Spend
- $0 paid API calls (free GitHub Actions CPU only)

## Review Disposition & Causal Trace Audit
- **Causal trace (`worker/provenance.py`):**
  - `K208` (`store/build.py`): 12 runs, 3 worker attempts (`openrouter_paid:deepseek` + `groq` + `nvidia`), merged PR #473 (`70301ac`); breaks: `missing_where_on_done`, `missing_slot_or_pr_on_call`.
  - `K239`: reached PR #517 (`nvidia` `27.14s` + `groq` `2.97s` after `openrouter_paid:deepseek` HTTP 403), `owner-only: keyed-merge`.
  - `K243` (`store/build.py`): 4 consecutive `worker-*` failures (`failed->failed`), all `nvidia/nemotron-3-ultra-550b-a55b` `status=0` `340s` timeouts -> `resplit` -> `decide_done` (`where=None`).
  - `ledger/calls.jsonl` (`2026-12-13..15`): `openrouter_paid` failed `32/32` with `HTTP 403` (`0/29` deepseek, `0/3` glm); `nvidia/nemotron-3-ultra-550b-a55b` had `109/586` (`18.6%`) `status=0` timeouts (`476` ok, `1` ok=False st=200).
  - Live `triage_loops(since="2026-12-12")`: `10` `failed->failed` pairs across `7` items (`K228`, `K230`, `K231`, `K237`, `K238`, `K242`, `K243`) = `8 http_403` + `2 timeout_status_0` (`0` logic/edit loops).
- **Review disposition (Sections 1–5):**
  1. **Close E2E loop:** Done on replay/code (`worker/provenance.py`, live `router/slots.py`, `runner/proposals/propose.py` lineage feedback, `experiment.yml` `49529215536` `closed_loop_ok=True`); wiring `ROUTER_OUTCOMES_JSON` inside `.github/workflows/worker.yml` is owner-only (`workflow_guard.py`).
  2. **Fix `router/selector.py`:** Done within `<80` lines (`78` lines): separated `cost_factors`, fixed USD-only cold start, added `effective_counts` decay/window and `update_outcome`; experiment `49529215536` shows `94.8%` outage waste cut (`6.75` vs `129.00`) and honest `fails` on `recovery_primary_share=0.129 < 0.25` (next: wall-clock stale-failure decay / re-probe floor).
  3. **Complete `store/`, `ledger/`, provenance:** Done (`experiments` table `41` verdicts `0` skipped, structured `body.forecast`/`body.actual`, `store/README.md` fixed, `worker/provenance.py` added; `router/bench*` remains prose reports).
  4. **Ops/Sandbox/Hygiene:** Loop triage done (`77` loop items, `105` total `failed->failed`, `10` post-Dec-12 all transport errors); C `fseek`/`ftell < 0` & `compose/test_compose.py` `ResourceWarning`s fixed; `runner/jail.py` (`needs_owner=True`) and remote branch pruning (`379` remote heads) left untouched for owner; `student_kn_pruned` optional size tie skipped as requested.
  5. **Longer-term / Defer:** Skipped dynamic capability/privilege changes (`workflow_guard.py`), kept git-backed `queue_ops.py`, deferred auto-transform discovery & fusion checkers.
