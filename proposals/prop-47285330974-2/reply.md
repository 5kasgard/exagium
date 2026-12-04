```hypothesis
Family: label-fm (Factorization Machine, k=4 factors). Captures pairwise feature interactions via low-rank factorization, critical for tabular data (e.g., education×occupation in Adult). The sum-squared trick yields O(d·k) inference (d=14, k=4), faster than MLP while modeling interactions. Exports per-byte lookup tables for linear + embedding weights.
Why it should beat label-linear: Linear model misses interactions; FM adds them with only ~4× more compute than linear (224 vs 56 ops/item) and ~86 KB weights. label-mlp16 (H=16) gets 0.8591 at 2325 Ir/item; FM targets >0.855 at <1000 Ir/item.
Failure signal: Dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 2325 (label-mlp16).
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train