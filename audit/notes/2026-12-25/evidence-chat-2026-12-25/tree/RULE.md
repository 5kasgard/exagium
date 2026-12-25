# Exploration: one decision tree as Q54's next family (written before the first run)

Question: Q54 says the cheapest artifact is the one whose structure is what the hardware already does. A single decision tree is
compare and branch, nothing else. No single tree has been tried in the project (only boosted ones, 3 to 18 times dearer than the MLPs).
Is it matched to the better of linear and mlp16, and cheaper than every baseline that counts, on text, adult and digits?

Data: transfer's TRAINING rows only, the same 80/20 split as the rule family's length test (seed 382). No eval, dev or test file is opened.
anomaly: its training rows only, 80/20, seed 382.

Method: best-first CART on the raw bytes (Gini). Tests: v <= t on every column, v == c on categorical ones. Leaf = most frequent class.
A best-first tree with K leaves is the first part of the one with more, so one fit gives the whole curve over K = 2 ... 4096.
Cost estimate before a C program exists: average depth on the held-out rows x 7 instructions + 25.

What follows from each answer (held-out rows):
- Matched (within 2 points of the better baseline, the coarse limit used on 12-24) on text AND adult, with an estimated cost below linear's:
  worth a registered step 3. K is fixed from these rows, then one run.
- Matched on one of them only: file it as a queue item with the numbers, no run now.
- Matched on none: record the null in the handoff; nothing is built.

Forecast: adult matched 0.85, text matched 0.60, digits matched 0.03, anomaly matched 0.30. Both text and adult 0.50.
