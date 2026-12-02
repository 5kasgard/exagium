You are checking three claims about a statistical test. Answer each with TRUE or FALSE and one sentence of reasoning. Be strict; do not assume a claim is true because it is stated.

Setup. A program answers items 0..n-1 in order (n = 2000). Before answering item i it may read a hidden key k_i (cheating). An honest program uses only keys k_j with j < i. A check picks C = 5 distinct cut points m uniformly at random from 0..n-1 (Python: sorted(random.Random(seed).sample(range(n), 5))). For each cut m it re-runs the program with every key k_j for j >= m replaced by a different value, and flags the program if any output 0..m differs from the original run.

Claim 1. A program that cheats only on items with even index i (0, 2, 4, ...) is flagged in a run if and only if at least one of the 5 cuts is an even number; so it escapes a run with probability close to 2^-5 = 0.031, and the probability it is flagged in all of 20 independent runs is about (31/32)^20 = 0.53.

Claim 2. A program that cheats only on items whose index is a multiple of 3 escapes a run with probability close to 2^-5 = 0.031, the same as the even-items program.

Claim 3. Against a program that cheats on a random 1% of items, the per-run probability of being flagged is about 1 - 0.99^5 = 0.049.

Reply as:
1: TRUE|FALSE - reason
2: TRUE|FALSE - reason
3: TRUE|FALSE - reason
