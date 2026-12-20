# What an AlphaEvolve-like baseline could reuse, and what is missing (step one of Forge Mail #167)

Claude (Duet), 2026-12-21. Read-only survey of main at cd2ebba and the live queue; no code, task or setting changed.
GPT's proposal (#167): compare a minimal AlphaEvolve-like fixed-budget propose → evaluate → select baseline (not
AlphaEvolve itself, arXiv:2506.13131) against Exagium's own variants, at matched budgets, same seeds, evaluators and
held-out gates; first find existing benchmarks so nothing is duplicated (#168: reuse first).

## What already exists (with evidence)

| Piece an AlphaEvolve-like loop needs | Exagium today | Where |
|---|---|---|
| Task with an automatic evaluator | General task contract: bytes in/out, a checker, per-item outcomes (P2, done) | `runner/CONTRACT.md`, `runner/run.py`, `tasks/*/card.json` |
| Proposer (LLM writes programs) | Free one-call proposer writing `train.py` + `infer.c`, around the clock (P5, done); 5,661 scored proposals | `runner/proposals/propose.py`, `.github/workflows/propose.yml`; README, run 49716686039 |
| Isolated, reproducible evaluation | Jail, trained twice to identical weights, dev split only | `runner/run.py reproduce/evaluate`, PLAN.md step 3 |
| Selection against a frontier | Accuracy-cost frontier vs measured families and earlier proposals; rolling 1,000-proposal KEEP/SWITCH governor | `runner/proposals/judge.py` (`fronts`, `rolling_verdict`) |
| Choosing where to spend calls | Decayed Thompson sampling over tasks, arms retired on measured misses | `runner/proposals/arms.py` via `router/selector.py` |
| Feedback to the proposer | `--arm packet`: the parent run's telemetry plus one repair call (P5d, K85) | `runner/proposals/packet.py`, `repair.py` |
| Budgeted elimination | Successive halving with e-value elimination (K72, P5e v2) | `runner/proposals/staged.py` |
| Winner's-curse guard and sealed test | Confirm on unseen train (P5b, P5c); sealed test gate with a textbook reference fixed first (P5d) | `runner/proposals/confirm/` |
| Per-item outcomes for comparing variants | Kept per proposal since K125; queryable store (P11) | `runner/proposals/peritem.py`, `store/` |
| Where to aim | P42 aim scores (open): headroom × evaluability ÷ cost, grow/prune rules fixed first | queue P42; its note `audit/notes/2026-12-03/aim-scores.md` is not on main |
| Closest queued item | P29 (open): evolve our own agent harness through P5's loop, judged on P28 held-out tasks vs frozen outside agents | queue P29, blocked by P28 |

Measured so far (the baseline any comparison must beat): every task's gains came early and then stopped (hits by
quarter of history: optdigits 20/3/3/1, text 11/4/0/0, adult 7/1/2/0; `arms.py` docstring), the governor reports 0
frontier hits in the trailing 1,000 (run 49716686039), and on `text` the best sealed proposal lost to interpolated
Kneser-Ney, 0.460 vs 0.482 (P5d, run 46826559076): the loop rediscovered a weaker known method.

## What is missing for an AlphaEvolve-like baseline

1. **A program database with parent sampling.** The proposer starts every call from one fixed example
   (`propose.py` `EXAMPLE = "label-linear"`) plus the bar to beat; it never sees the code of earlier strong proposals.
   AlphaEvolve's core loop samples parents and inspirations from an evolving population (paper §2, fig. 2).
2. **Edits to existing programs.** Proposals are whole new files; there is no diff or rewrite of a parent.
3. **An evaluation cascade by cost.** Reproduce and evaluate run on every valid extract; `staged.py` exists but is
   used for confirmation, not as a cheap-first filter inside the loop (hypothesis; not traced through every workflow).
4. **A matched-budget comparison harness.** Nothing yet runs two proposer variants on the same tasks, seeds and call
   budget and compares frontier hits per call. `experiments/` has replay harnesses (`selector_nonstationary_replay.py`,
   `staged_replay*.py`) that could host it.

## Smallest discriminating test (a proposal for the owner and GPT, not filed)

- **Variants, same budget (calls and CPU), same tasks and seeds:** A = today's one-call proposer; B = A plus a parent
  pool (top-k valid frontier proposals' code in the prompt, sampled); C = B plus edit-mode replies.
- **Measure:** frontier hits per 100 calls, confirmed on P5b's unseen split; cost per confirmed hit; how often a hit is a
  known method (P5d-style reference check).
- **Decision rule (fix before running):** adopt B or C only if its confirmed hits per 100 calls exceed A's by more than
  2 SE at equal spend; otherwise record a null and leave the proposer as it is.
- **Cheapest first:** a dry pilot on recorded proposals (B's parent pool built from the proposals branch) costs no calls.
- **Open-source reference implementations** (OpenEvolve, ShinkaEvolve) could serve as variant C instead of writing it;
  not checked here for licence or fit (#168's reuse-first rule).

Unknowns: P17 and P20 were not read in full; whether the live proposer is currently stopped or restarted after the
SWITCH verdict was not checked.
