```hypothesis
Family: label-fm (Factorization Machine on raw byte fields).
Why: Adult has 14 heterogeneous fields; FM captures pairwise interactions via low-rank latent vectors (O(k·d) inference), beating linear models without MLP cost. Raw bytes (0–255) as categorical indices avoid manual encoding.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 2000, interactions don't justify complexity.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
   