# P5c: do the proposer's new leaders hold on data the selection never saw? (plan fixed before any run, 2026-12-02)

**Why.** Since P5b (2026-11-20) the proposer kept running: 2,894 proposals, 1,692 valid (proposals branch at
d98de1e9b52e5e80662c61cfa435f3e8aa8299b2, LEADERBOARD.md). Its dev leaders now read above every family on two tasks:
text 0.4998 (label-gbdt 0.3923 on dev, runner/results/2026-11-19-p3-step1) and digits 0.9906 (label-gbdt 0.9791).
These are the best of hundreds of dev scores: P5b measured that on digits such a leader can tie the best family on held-out
data. Nobody checked the new ones. This is the product's own question (does the loop find better models?), so it comes
before more machinery.

**Candidates, fixed now** (top 5 by dev accuracy per task among valid, distinct proposals at d98de1e):
- text: prop-46084072558-2 (0.4998), prop-44879338368-2 (0.4527), prop-46263009076-2 (0.4430), prop-44953670791-2 (0.4422),
  prop-45319134398-2 (0.4422);
- optdigits: prop-46768330808-0 (0.9906), prop-44847957236-1, prop-44886495335-1, prop-44917040500-1, prop-44929503127-1
  (each 0.9885).
- adult is not run: its leader (0.8680) is within 0.5 SE of label-gbdt on dev (0.8664), so rule 1 could not hold.
Baselines label-gbdt, label-mlp16, label-linear and majority, as in P5b.

**Data.** confirm.yml with these inputs: the task's train split cut 80/20 by runner/proposals/confirm/split.py, seed
20261202; every candidate and baseline retrains on the 80% and is scored on the held-out 20%. Neither dev nor test is used.
Same caveat as P5b: the held-out items were in train when the proposals were scored on dev, so this removes selection on
dev, not every possible fit to train.

**Rules, fixed now** (P5b's, unchanged; decided by runner/proposals/confirm/decide.py):
1. "Above every family" stands for a proposal if its paired difference over each of gbdt, mlp16 and linear exceeds 2 SE.
2. An advance on the accuracy-cost front if no baseline is at least as accurate (within 1 paired SE) and cheaper in Ir/item.
3. Winner's curse: the five's mean drop from dev to confirmation accuracy, minus the baselines' mean drop.

**What a result changes.** Rule 1 holding for any text proposal is the Forge's first proposal confirmed above every family
on held-out data: it goes into the README's Best result and Progress, with this run's id. Rule 1 holding for none means the
dev leaderboard overstates progress, and the proposer's ranking needs a held-out check built in before anything else.

**Forecast (Claude, before running).** text: rule 1 holds for prop-46084072558-2 (p = 0.75) and for at least 3 of 5
(p = 0.5); rule 2 advances at least 1 (p = 0.6, gbdt costs 131,154 Ir/item on text dev). optdigits: rule 1 holds for 0 of 5
(p = 0.65, as in P5b). Rule 3: proposals drop more than baselines on both tasks (p = 0.7).

**Runs.** Two dispatches of confirm.yml once this lands on main:
- task=text, proposals as above, commit d98de1e9b52e5e80662c61cfa435f3e8aa8299b2, seed 20261202;
- task=optdigits, proposals as above, same commit and seed.
Results and DECISION.md go to runner/results/2026-12-0x-p5c/ with the run ids.
