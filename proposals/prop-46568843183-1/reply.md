```hypothesis
Family: label-embed (low-rank embedding-based linear classifier). Each pixel value (0-255) gets a learned K-dim embedding per position; summed embeddings feed a linear layer. Captures non-linear per-pixel responses (rank-K vs rank-1 for label-linear) with 2.5x smaller weights and 2x faster inference (K=4: ~300 FMAs vs 640). Expected to beat label-linear (0.9613) on optdigits dev. Failure if dev accuracy <= 0.9613 or instructions/item >= 5058.
```
```python
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i +