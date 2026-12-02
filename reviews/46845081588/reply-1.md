<!-- nvidia nvidia/nemotron-3-ultra-550b-a55b status=200 latency=169.28s -->

1: TRUE - If cheating on item i means reading k_i, then a cut m flags the program exactly when m is even (since only then does the program read k_m which gets replaced), so the run flags iff at least one of 5 random cuts is even; escape probability is (1/2)^5 ≈ 1/32, and being flagged in all 20 runs is (31/32)^20 ≈ 0.53.

2: FALSE - Cheating on multiples of 3 means reading k_i for those items, so a cut flags iff it is a multiple of 3; the probability a random cut is a multiple of 3 is about 1/3, so escape probability is (2/3)^5 ≈ 0.13, not 0.031.

3: TRUE - Cheating on a random 1% of items means each cut has probability 0.01 of hitting a cheated item, so the probability no cut flags in a run is ≈ 0.99^5, giving flag probability ≈ 1 - 0.99^5 ≈ 0.049.
