```hypothesis
Family: label-elm (Extreme Learning Machine). A random fixed ReLU hidden layer exported as per-byte lookup tables over the 0..16 pixels, plus a ridge-regressed linear readout; hidden size H and ridge lambda are chosen on the card's tuning split (last 20% of train.in), then the readout is refit on all of train. Random ReLU features form a rich nonlinear kernel, so on 8x8 digits it should match label-mlp16 (~0.977) and challenge label-gbdt (0.9791), while inference is one small dense pass (far cheaper than GBDT tree walks). It fails to satisfy the goal if dev accuracy is below ~0.965 or instructions/item exceed label-gbdt's 41743.
```

```python
"""label-elm: Extreme Learning Machine for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Random fixed ReLU hidden layer (per-byte lookup tables); output layer learned by ridge regression
(closed form). H and lambda are chosen on the card's tuning split, then the readout is refit on
all of train. Format: int32 magic 0x454C4D31 ("ELM1"), d, H, C; float32 T[d][256][H], b1[H],
W2[H][C], b2[C]."""
import json, math, os, struct, sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

MAGIC = 0x454C4D31
SEED = 1
HS = (32, 64, 128, 256)
LAMBDA = (1e-4, 1e-3, 1e-2, 1e-1)


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        (k,) = struct.unpack_from("<I", data, i)
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def one_hot(y, C):
    Y = np.zeros((y.shape[0], C), dtype=np.float64)
    Y[np.arange(y.shape[0]), y] = 1.0
    return Y


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = int(card["input"]["bytes"])
    C = int(card["classes"])
    n = X.shape[0]
    n_tune = max(1, int(math.ceil(0.2 * n)))
    n_tr = n - n_tune
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd <= 0.0] = 1.0
    V = np.arange(256, dtype=np.float64)
    E = ((V[None, :] - mu[:, None]) / sd[:, None])  # (d, 256)
    Xtr, ytr = X[:n_tr], y[:n_tr]
    Xtu, ytu = X[n_tr:], y[n_tr:]
    Atr = (Xtr.astype(np.float64) - mu) / sd
    Atu = (Xtu.astype(np.float64) - mu) / sd
    Ytr = one_hot(ytr, C)
    rng = np.random.default_rng(SEED)
    best = None  # (acc, H, lam, W1, b1)
    for H in HS:
        W1 = (rng.uniform(-1.0, 1.0, (d, H)) * math.sqrt(6.0 / d)).astype(np.float64)
        b1 = np.zeros(H, dtype=np.float64)
        Htr = np.maximum(Atr @ W1 + b1, 0.0)
        Htu = np.maximum(Atu @ W1 + b1, 0.0)
        for lam in LAMBDA:
            G = Htr.T @ Htr + lam * np.eye(H)
            W2 = np.linalg.solve(G, Htr.T @ Ytr)
            pred = (Htu @ W2).argmax(axis=1)
            acc = float((pred == ytu).mean())
            if best is None:
                best = (acc, H, lam, W1, b1)
            else:
                b0, bH, bL = best[0], best[1], best[2]
                better = (acc > b0) or (abs(acc - b0) <= 1e-12 and (
                    H < bH or (H == bH and lam < bL)))
                if better:
                    best = (acc, H, lam, W1, b1)
    acc, H, lam, W1, b1 = best
    # refit readout on all of train (bias learned via an intercept column)
    A = (X.astype(np.float64) - mu) / sd
    Hh = np.maximum(A @ W1 + b1, 0.0)
    Hh = np.concatenate([Hh, np.ones((n, 1), dtype=np.float64)], axis=1)
    Y = one_hot(y, C)
    G = Hh.T @ Hh + lam * np.eye(H + 1)
    W2full = np.linalg.solve(G, Hh.T @ Y)
    W2 = np.array(W2full[:H, :], dtype=np.float64)
    b2 = np.array(W2full[H, :], dtype=np.float64)
    T = np.empty((d, 256, H), dtype=np.float64)
    for j in range(d):
        T[j] = E[j][:, None] * W1[j][None, :]
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-elm: Extreme Learning Machine inference: ./infer weights.bin in.rec N
 * Format: see train.py (MAGIC 0x454C4D31). Fixed random ReLU hidden layer plus linear readout.
 * Writes exactly N output records (one byte: argmax class, first max wins). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x454C4D31u

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { per