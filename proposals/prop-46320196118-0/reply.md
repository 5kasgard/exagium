```hypothesis
Family: label-fm (Factorization Machine, degree 2).  
Why: Adult has strong pairwise interactions (e.g., education×occupation, marital-status×sex). A rank-8 FM captures these with O(d·k) parameters and O(d·k) inference, faster than a hidden layer.  
Failure signal: If dev accuracy ≤ label-linear (0.8524) or inference cost exceeds label-linear by >2×, the family does not justify its complexity.
```

```python
"""Factorization Machine (degree 2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes each byte as a categorical field (256 values). Learns w0, w[field][value], V[field][value][k].
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all data.
Exports: int32 magic 0x464D31, d, k, C; float32 w0, w[d*256], V[d*256*k]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split
RANKS = [4, 8, 16]
LRS = [0.01, 0.03, 0.1]
L2S = [1e-4, 1e-3, 1e-2]
EPOCHS_TUNE = 10
EPOCHS_FULL = 20
BATCH = 64
MOMENTUM = 0.9
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(X, w0, w, V, k):
    """X: (B, d) uint8. Returns logits (B,)."""
    B, d = X.shape
    # linear part
    linear = w0 + np.sum(w[np.arange(d), X.T].T, axis=1)
    # interaction part
    V_batch = V[np.arange(d), X.T].transpose(1, 0, 2)  # (B, d, k)
    S = np.sum(V_batch, axis=1)                        # (B, k)
    inter = 0.5 * np.sum(S * S - np.sum(V_batch * V_batch, axis=1), axis=1)
    return linear + inter

def fm_train(X, y, d, k, lr, l2, epochs, rng, w0_init=None, w_init=None, V_init=None):
    """Returns trained (w0, w, V)."""
    n = X.shape[0]
    if w0_init is None:
        w0 = 0.0
        w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
        V = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    else:
        w0, w, V = w0_init, w_init.copy(), V_init.copy()
    v_w0, v_w, v_V = 0.0, np.zeros_like(w), np.zeros_like(V)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            B = len(yb)
            # forward
            linear = w0 + np.sum(w[np.arange(d), Xb.T].T, axis=1)
            V_batch = V[np.arange(d), Xb.T].transpose(1, 0, 2)
            S = np.sum(V_batch, axis=1)
            inter = 0.5 * np.sum(S * S - np.sum(V_batch * V_batch, axis=1), axis=1)
            logit = linear + inter
            p = 1.0 / (1.0 + np.exp(-logit))
            g = p - yb  # (B,)
            # gradients
            grad_w0 = np.mean(g)
            grad_w = np.zeros_like(w)
            for j in range(d):
                np.add.at(grad_w[j], Xb[:, j], g)
            grad_w /= B
            grad_V = np.zeros_like(V)
            for j in range(d):
                for f in range(k):
                    val = g * (S[:, f] - V_batch[:, j, f])
                    np.add.at(grad_V[j, :, f], Xb[:, j], val)
            grad_V /= B
            # L2
            grad_w += l2 * w
            grad_V += l2 * V
            # momentum update
            t += 1
            v_w0 = MOMENTUM * v_w0 + (1 - MOMENTUM) * grad_w0
            v_w = MOMENTUM * v_w + (1 - MOMENTUM) * grad_w
            v_V = MOMENTUM * v_V + (1 - MOMENTUM) * grad_V
            w0 -= lr * v_w0
            w -= lr * v_w
            V -= lr * v_V
    return w0, w, V

def evaluate(X, y, w0, w, V, k):
    logit = fm_forward(X, w0, w, V, k)
    pred = (logit > 0).astype(np.int64)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    # split: last 20% for tuning
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_model = None

    for k in RANKS:
        for lr in LRS:
            for l2 in L2S:
                # deterministic init per config
                cfg_rng = np.random.default_rng(SEED + k * 1000 + int(lr * 10000) + int(l2 * 100000))
                w0, w, V = fm_train(X_tr, y_tr, d, k, lr, l2, EPOCHS_TUNE, cfg_rng)
                acc = evaluate(X_val, y_val, w0, w, V, k)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_model = (w0.copy(), w.copy(), V.copy())

    k, lr, l2 = best_params
    # retrain on full data
    full_rng = np.random.default_rng(SEED)
    w0, w, V = fm_train(X, y, d, k, lr, l2, EPOCHS_FULL, full_rng, *best_model)

    # write weights
    magic = 0x464D31  # "FM1"
    header = struct.pack("<4i", magic, d, k, C)
    w0_bytes = np.array([w0], dtype="<f4").tobytes()
    w_bytes = w.astype("<f4").tobytes()
    V_bytes = V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + w0_bytes + w_bytes + V_bytes)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class 0 or 1).
 * Weights format: int32 magic=0x464D31, d, k, C; float32 w0, w[d*256], V[d*256*k]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = p + 1 + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char pred;

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float logit = w0;
        float sum_V[16], sum_V2[16];  /* k <= 16 by grid */
        for (int f = 0; f < k; f++) { sum_V[f] = 0.0f; sum_V2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            logit += w[(long)j * 256 + v];
            const float *Vjv = V + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = Vjv[f];
                sum_V[f] += val;
                sum_V2[f] += val * val;
            }
        }
        for (int f = 0; f < k; f++) {
            logit += 0.5f * (sum_V[f] * sum_V[f] - sum_V2[f]);
        }
        pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```