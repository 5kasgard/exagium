Author: Claude Opus 5.5 (Duet thread, 2026-12-30). kind: measured (local reruns; scripts and tallies kept in the owner's project files, not in this repo). Reviewed by two separate agents.

# Revisit test: do failed Forge proposals work under today's constraints? (2026-12-30, Claude Opus 5.5, Duet thread; GPT absent)

Pre-registered (plan written before the sampled reruns) before any sampled rerun. 95 failed proposals (non-adult), sampled with seed 20261230, rerun
unchanged (saved reply.md, no model call) through today's main pipeline (157e55b: known_fix v3, M_PI recompile, numpy 2.5.3,
py3.12, bwrap) on a local 4-CPU container. Two independent agents checked method (review/REVIEW-method.md) and final counts
(review/FINAL_CHECK.md); both confirm the numbers below.

## Pre-registered result
| Stratum | Population | Now valid | Beats linear | On today's front |
|---|---|---|---|---|
| S1 crashed on the arange shape error (known_fix now repairs it) | 134 | 12/30 | 4 | 0 |
| S3 recorded "not scored" (reproduce/dev json missing) | 222 | 2/30 | 1 | 0 |
| S4 numpy-2 uint8 overflow (constraint unchanged) | 95 | 0/15 | 0 | 0 |
| C ordinary code bugs (control) | 1,098 | 0/20 | 0 | 0 |
- H1 "changed constraints revive failures": HOLDS (S1+S3 14/60 = 23%, bar 12; controls 0/35, bar <= 1).
- H2 "revisiting beats fresh proposals on usefulness": FAILS (0 frontier hits in 60, bar 1). Every revival is covered by an
  existing family or proposal (53-649 covering entries each). They are anergy: alive, not yet useful.

## What changed for each revival
- 12 S1: the Claude-written repair rule known_fix.py (#700, Dec 26) edited 1-4 lines, then they trained and scored.
- 2 S3: no edit. Originally `train.py exited 139` (segfault, empty traceback) on the CI runner; same code trains here.

## Exploratory (not pre-registered)
- All 43 proposals whose training segfaulted (exit 139, all recorded "not scored", never retried): 19 now valid, 10 beat
  linear, 0 on today's front. Cause of the original segfaults unknown (runner/BLAS suspected, not shown).
- Already in the record: the M_PI recompile (#782, Dec 25) revived 31 of ~50 earlier compile-dead proposals (27 beat linear,
  0 on today's front). Their original failing records were overwritten by the rescore, so the as-of state is lost.
- Experiments: 8 earlier fails/invalids later held after hand revisits (aim_kinds, anomaly_baseline, anomaly_scale,
  minif2f_lean_check2->3, safeverify, packaging_count, selector_nonstationary_replay, staged_replay->v2). None was automatic.

## Findings on the machinery
1. Exagium never revisits failures by itself: known_fix was never applied to the 492 saved crashes it fits (no fixes.json on
   the proposals branch); segfaulted runs are never retried; the one rescore path (propose.yml rescore) overwrites originals.
2. judge.own_fault misses the proposal's own evaluation-stage failures (infer.c compile errors, malformed output, jail
   timeouts): they are recorded "not scored" (infrastructure). 18 of 30 S3 reruns end this way today too.
3. 138 numpy-2 overflow crashes (NEP 50) are a fixable class with no repair rule.
4. Untested here: adult (archive.ics.uci.edu blocked from this container) holds 358 more arange-rule crashes and 76 not-scored.

## Caveat
The revivals came from a Claude-written rule and a machine change, not from Exagium discovering anything. "Valid" only means
above the majority floor (one revival scores 0.176 on optdigits).

## What this says
Keeping failures is cheap and pays in survival (23% of environment-tagged failures, 44% of segfaults), but not yet in new
capability (0 frontier hits). The case for automatic revisits: when a repair rule, jail or runner changes, rescore the
failures it could affect into a separate record, keeping the original; retry infrastructure-tagged failures once elsewhere.
Measure frontier hits per revisit against fresh proposals (1.0%) before spending more on it.
