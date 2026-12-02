<!-- groq openai/gpt-oss-120b status=200 latency=4.03s -->

1: TRUE – the program is flagged exactly when a cut lands on an even index, so the escape chance is (½)^5≈0.031 and the per‑run flag probability is 31/32, giving (31/32)^20≈0.53 for 20 runs.  
2: FALSE – cuts must hit a multiple‑of‑3 index to detect cheating; the chance a cut hits such an index is 1/3, so escaping a run is roughly (2/3)^5≈0.13, not 2⁻⁵.  
3: TRUE – with ≈1 % (≈20) cheating positions, the chance none of the 5 distinct cuts hit them is C(1980,5)/C(2000,5)≈0.99⁵, so the flag probability is about 1‑0.99⁵≈0.049.
