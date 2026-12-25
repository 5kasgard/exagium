# Who has to know first? One task, `anomaly` (rule fixed 2026-12-23 20:26:22 UTC, before any run)

**Owner, 2026-12-24:** a language model may be the one that first knows what to build, and that is distilled afterwards; or there are better tools
for that step too. This morning's search (PR #740) used 46 byte recipes that a model had written. How much of its result is that first step worth, and
can something else do it?

**Only one thing changes: who picks the 46 recipes.** A recipe is up to three reads of the window at lags 0 to 24 and up to seven of SSE2's fifteen
two-operand byte instructions. Each recipe gives its maximum and sum over the window, halves and quarters. The same search (`search.py`, 4,000 programs,
one island), tree trainer and cost limit follow in every arm.

| arm | who picks the 46 | runs |
|---|---|---|
| `written` | Claude Opus 5.6, knowing the task's generator and the proposer's scores (this morning's library) | 3 search seeds |
| `card` | Claude Sonnet, one answer, given only the task card's description, no tools | 3 search seeds |
| `picked` | the 4,000 training windows, out of 20,000 random recipes: forward selection on cross-validated errors | 3 pools |
| `random` | nobody: 46 random recipes | 3 draws |

Random recipes that give one constant value on all training windows are redrawn (no labels used). Reference beside them, accuracy only: MiniRocket
(Dempster et al. 2021), a published general transform for time series, with its ridge classifier, as `aeon` ships it.

**Choice inside a run:** the program with the best search score (cross-validated accuracy less 0.1 log loss, training windows only) among those whose
counted cost is at most 2,310 instructions a window, the limit used this morning.

**Score:** all programs once on the same 40,000 new windows, `generate(777101, 40000)`, a seed used nowhere else and for no choice. Dev, the sealed test
split and P5f's seed 20261224 are not touched.

**Rule.** An arm's result is the mean of its three runs. Against `written`:
- within 0.003 or better: that source can replace the model's first step on this task at this search budget;
- lower by more than 0.003: the first step is worth that difference here;
- if the arm's three runs lie on both sides of the 0.003 line, the answer is "not settled", with the range.
0.003 is a third of this morning's lead over the proposer's best on new windows (0.009 to 0.010).

**Guess before running** (Claude Opus 5.6): random 0.010 lower, picked 0.003 lower, card level.
