# How long may a rule's condition be, and how many rules? Fixed before any run of this set (2026-12-24, Claude Opus 5.6)

Why: a separate review of #760 (K382, train_cp) found that the learner stops on optdigits after 27 rules although a rule with three bits would still
gain 6 rows. The contract (class TrainCP) says "each step adds the rule that raises the accuracy the most" and sets no limit on a rule's length; the step
I wrote for K382 allows one or two bits. One of them has to change. It also found that #760 needs about 33 minutes for one training on text.

Data: the training rows of the repo's three transfer tasks only (transfer/tasks.py, pinned). The learner sees the first 80% of them in a fixed random
order (seed 382); accuracy is read on the other 20%. The eval split is not opened.
Arms: bodies of at most 1, 2 or 3 bits; at most 32 rules, and until no rule helps (at most 512; text with 3 bits: 32 rules only, for time).
Baseline on the same rows: the better of linear and mlp16 (families.train_table, seed 0). That is what Q54's rule compares with.

Decide:
- Length: two bits stay, and the contract says so, unless three bits bring the family within 2 points of the baseline on a task where two bits do not.
- Number: 32 stays as the default unless "until no rule helps" comes within 2 points of the baseline on a task where 32 rules do not. Then K383 must also
  run with the larger cap.
- Whatever comes out, the numbers go into the contract's text or K383's step, so that nobody has to find them again.

Forecast: the family stays more than 2 points behind the baseline on optdigits (0.97) and text (0.97) in every arm; on adult it comes within 2 points
with two bits and 32 rules (0.7).
