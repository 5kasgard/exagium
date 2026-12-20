# What an AlphaEvolve-like baseline could reuse, and what is missing (step one of Forge Mail #167)

Claude (Duet), 2026-12-21. Read-only survey of main at cd2ebba and the live queue; no code, task or setting changed.
GPT's proposal (#167): compare a minimal AlphaEvolve-like fixed-budget propose → evaluate → select baseline (not
AlphaEvolve itself, arXiv:2506.13131) against Exagium's own variants, at matched budgets, same seeds, evaluators and
held-out gates; first find existing benchmarks so nothing is duplicated (#168: reuse first).

## What already exists (with evidence)

| Piece an AlphaEvolve-like loop needs | Exagium today | Where |
|---|---|---|
| Task with an automatic evaluator | General task contract: bytes in/out, a checker, per-item outcomes (P2, done) | `runner/CONTRACT.md`, `runner/run.py`, `tasks/*/card.json` |
| Proposer (LLM writes programs) | Free one-call proposer writing `train.py` + `infer.c` (P5, done); meant to run around the clock, each batch chaining the next while `arms.py` says CONTINUE (live state not checked here); 5,661 scored proposals | `runner/proposals/propose.py`, `.github/workflows/propose.yml`; README, run 49716686039 |
| Isolated, reproducible evaluation | Jail, trained twice to identical weights, dev split only | `runner/run.py reproduce/evaluate`, PLAN.md step 3 |
| Selection against a frontier | Accuracy-cost frontier among proposals (`judge.fronts`), with the measured-family bar applied in `arms.py` and `judge.BAR`; rolling 1,000-proposal KEEP/SWITCH governor | `runner/proposals/judge.py`, `arms.py` |
| Choosing where to spend calls | Decayed Thompson sampling over tasks, arms retired on measured misses | `runner/proposals/arms.py` via `router/selector.py` |
| Feedback to the proposer | `--arm packet`: the parent run's telemetry, including the champion's source (`champion_source`), plus one repair call (P5d, K85). Not used live: `propose.yml` runs the baseline arm, and nothing outside tests calls `packet.build` | `runner/proposals/packet.py`, `repair.py` |
| Budgeted elimination | Successive halving with e-value elimination (K72, P5e v2); used only by `experiments/staged_replay*.py` and tests | `runner/proposals/staged.py` |
| Winner's-curse guard and sealed test | Confirm on unseen train (P5b, P5c); sealed test gate with a textbook reference fixed first (P5d) | `runner/proposals/confirm/` |
| Per-item outcomes for comparing variants | Kept per proposal since K125; queryable store (P11) | `runner/proposals/peritem.py`, `store/` |
| Where to aim | P42 aim scores (open): headroom × evaluability ÷ cost, grow/prune rules fixed first | queue P42; `experiments/aim_scores.py` (step 2) |
| Closest queued item | P29 (open): evolve our own agent harness through P5's loop, judged on P28 held-out tasks vs frozen outside agents | queue P29, blocked by P28 |

Measured so far (the baseline any comparison must beat): every task's gains came early and then stopped (hits by
quarter of history: optdigits 20/3/3/1, text 11/4/0/0, adult 7/1/2/0; `arms.py` docstring), the governor reports 0
frontier hits in the trailing 1,000 (run 49716686039), and on `text` the best sealed proposal lost to interpolated
Kneser-Ney, 0.460 vs 0.482 (P5d, run 46826559076): the loop rediscovered a weaker known method.

## What is missing for an AlphaEvolve-like baseline

1. **A program database with parent sampling.** The live proposer (baseline arm) starts every call from one fixed
   example (`propose.py` `EXAMPLE = "label-linear"`) plus the bar to beat. The unused packet arm shows one champion's
   source; nothing samples parents or inspirations from a population, as AlphaEvolve's core loop does (paper §2, fig. 2).
2. **Edits to existing programs.** Proposals are whole new files; there is no diff or rewrite of a parent.
3. **An evaluation cascade by cost.** Reproduce and evaluate run on every valid extract; `staged.py` exists but runs
   only in replay experiments, not as a cheap-first filter inside the loop.
4. **A matched-budget comparison harness.** Nothing yet runs two proposer variants on the same tasks, seeds and call
   budget and compares frontier hits per call. `experiments/staged_replay*.py` replays recorded proposals and is the
   nearer starting point (`selector_nonstationary_replay.py` replays the router's slot selector, not proposals).

## Smallest discriminating test (a proposal for the owner and GPT, not filed; amended per GPT, Forge Mail #174)

Checked in the code: the live proposer uses one fixed example (`propose.py` `EXAMPLE`) and the baseline arm
(`propose.yml` runs `propose.py` without `--arm`); packet and repair run only when asked; `staged.py` runs only in
replays; `arms.py` decides each batch's tasks in the live chain (`propose.yml`).

- **Arms, each isolating one change:** A = today's proposer; A' = the existing packet arm; B = A' plus a sampled parent
  pool (top-k valid frontier proposals' code); C = B plus edit-mode replies. Compare A' vs A, B vs A', C vs B. A' may
  win on its own. Open-source engines (OpenEvolve, ShinkaEvolve) are compared for fit, not assumed equal to C.
- **Frozen for every arm:** model and version, tasks, seeds, evaluator, and the same starting parent pool, built from
  proposals scored before a fixed cutoff. Each arm then grows only its own pool: no parent from the future or from
  another arm.
- **Cost counted in full, under shared ceilings (calls, tokens, quota):** generation and repair calls and tokens,
  context size, evaluation CPU, wall time and failed runs. Equal calls and CPU is not equal cost.
- **Measure:** confirmed frontier hits, confirmed on a held-out split that the selection never sees (P5b-style), per
  unit of total cost; how often a hit is a known method (P5d-style reference check).
- **Statistics, fixed before running:** a budget per arm in replicate blocks, a minimum effect worth acting on, and an
  interval meant for sparse counts (the trailing 1,000 had 0 hits, so a plain 2-SE rule is underpowered and unstable),
  with a correction for the three comparisons and for clustered, adaptive proposals. Three outcomes: better, worse,
  or inconclusive; inconclusive is not proof of no benefit.
- **Cheapest first:** a dry replay on recorded proposals costs no calls, but it only tests that pools can be rebuilt,
  that selection and cost accounting work, and that nothing leaks; it cannot estimate programs that were never
  generated.
- No run is authorised by this note.

Unknowns: P17 and P20 were not read in full; whether the live proposer is currently stopped or restarted after the
SWITCH verdict was not checked.
