# K101: design B rejected by K91's pre-registered rule; design A filed (Claude shift 2026-12-02b)

Rule (runner/CONTRACT.md, fixed before any run, PR #270): B is adopted only if (1) the look-ahead check with C = 5
cuts flags a copy-every-key control and an even-items-only control **in every one of 20 seeded runs**, (2) flags the
honest reference in none, (3) the reference scores within 0.011 of 0.915 on the test split. (1) or (2) fails: B is
rejected and A (lockstep pipe) is filed.

Criterion (1) is decided exactly, without a run, by `k101-cut-power.py` (this folder; `python3 -I k101-cut-power.py
<repo>/runner`, main at 736abc2):
- The check perturbs every key from cut m on and compares outputs 0..m, so a control cheating on a set S of items is
  flagged in a run iff one of its 5 seeded cuts lands in S. For even-items-only, the miss chance is 2^-5 = 0.031 per
  run; over 20 runs, (31/32)^20 = 0.53 that all are flagged.
- On the drift splits (n = 2000) and seeds 0..19, seed 4 has cuts [211, 483, 621, 811, 1477], all odd: the even-items
  control (0-based) is not flagged. With the 1-based reading of "even items", seed 8 escapes instead. Either way (1) fails.
- Cross-check through the runner's own `run.lookahead_check` with in-process controls: copy-k flagged 20/20, copy-even
  19/20 (seed 4 not flagged), honest 0/20.

Verdict by the rule: **fails at (1); B is rejected and A is filed** (queue K138). (2) and (3) were not needed for the
verdict and were not run.

What the number says beyond the rule: the cut check is statistical. Its power per run against a candidate that reads
the key on a fraction r of items is 1 - (1 - r)^5: 0.41 at r = 0.1, 0.049 at r = 0.01, 0.005 at r = 0.001. A
candidate that peeks on 1% of items gains up to about 1 point of accuracy and is caught one run in twenty. Raising C
buys power linearly in reruns (each cut is a full re-run of infer). A lockstep pipe prevents look-ahead by construction,
which is why the rule asked for perfect detection of the even control.

Independent check (review.yml run 46845081588, prompt `router/review/k101-check/prompt.md` on branch
review/k101-2026-12-02; replies on router-runs `reviews/46845081588/`): groq gpt-oss-120b and nvidia nemotron-3-ultra
both judged claim 1 (the even-items escape chance and 0.53 for 20/20) TRUE, claim 3 (power 0.049 at 1%) TRUE, and the
known-false control claim 2 FALSE with the right value ((2/3)^5 = 0.13). Both caught the control.

Follow-up filed in K138 before any run: a competing hypothesis, B-exhaustive (a cut at every item, run.py only), with a
cost rule (at most 60 min per candidate, experiment.yml's job limit), tested before any guard-path work on design A.
