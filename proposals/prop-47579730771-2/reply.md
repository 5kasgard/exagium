```hypothesis
Family: label-fm (factorization machine on 14 byte-wide fields).
Why: The Adult task has 14 features already quantized to 256 bins each. A factorization machine models all pairwise interactions with a low-rank embedding (rank 8), capturing non-linearities that a linear model misses, while keeping inference O(d*k) ≈ 112 multiply-adds per item. This should beat label-linear (0.8524) and approach label-gbdt (0.8664) at a fraction of the CPU cost.
Failure signal: dev accuracy ≤ 0.8524 or instructions/item ≥ 1500 (2× label-linear).
```

```python
"""Factorization Machine for tabular byte features (14 fields, 256 values each).
Train: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only. Uses last 20% of train.in for
hyperparameter selection (rank k ∈ {4,8,16}, lr ∈ {0.01,0.03}, epochs ∈ {5,10}),
then retrains on all data with the best setting.
Weights format (little-endian):
  uint32 magic=0x464D5F31 ('FM_1'), d=14, k, C=2
  float32 w0
  float32 w[d][256]
  float32 v[d][256][k]"""
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 64
L2 = 1e-4
GRID = {"k": [4, 8, 16], "lr": [0.01, 0.03], "epochs": [5, 10]}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(X, w0, w, v):  # X: (n,d) uint8
    n, d = X.shape
    k = v.shape[2]
    lin = w0 + np.sum(w[np.arange(d), X], axis=1)  # (n,)
    sum_v = np.sum(v[np.arange(d), X], axis=1)     # (n,k)
    sum_v2 = np.sum(v[np.arange(d), X] ** 2, axis=1)
    inter = 0.5 * np.sum(sum_v ** 2 - sum_v2, axis=1)
    return lin + inter

def train_fm(X, y, k, lr, epochs, rng):
    n, d = X.shape
    w0 = 0.0
    w = np.zeros((d, 256), np.float32)
    v = (rng.normal(0, 0.01, (d, 256, k))).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_v = np.zeros_like(v); v_v = np.zeros_like(v)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]; yi = y[idx]
            # forward
            lin = w0 + np.sum(w[np.arange(d), xi], axis=1)
            sum_v = np.sum(v[np.arange(d), xi], axis=1)
            sum_v2 = np.sum(v[np.arange(d), xi] ** 2, axis=1)
            inter = 0.5 * np.sum(sum_v ** 2 - sum_v2, axis=1)
            logits = lin + inter
            p = sigmoid(logits)
            # gradient of binary cross-entropy
            grad = (p - yi).astype(np.float32)  # (B,)
            # linear gradients
            g_w0 = grad.mean()
            g_w = np.zeros_like(w)
            g_v = np.zeros_like(v)
            for j in range(d):
                vals = xi[:, j]
                g_w[j] = np.bincount(vals, weights=grad, minlength=256) / BATCH
                # interaction gradients
                v_j = v[j, vals]  # (B,k)
                sum_v_ = sum_v - v_j
                for u in range(k):
                    g_v[j, vals, u] = np.bincount(vals, weights=grad * sum_v_[:, u], minlength=256) / BATCH
            # L2
            g_w += L2 * w
            g_v += L2 * v
            # Adam updates
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= lr * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # v
            m_v = beta1 * m_v + (1 - beta1) * g_v
            v_v = beta2 * v_v + (1 - beta2) * g_v * g_v
            v -= lr * (m_v / (1 - beta1 ** t)) / (np.sqrt(v_v / (1 - beta2 ** t)) + eps)
    return w0, w, v

def accuracy(X, y, w0, w, v):
    logits = fm_forward(X, w0, w, v)
    pred = (logits > 0).astype(np.int64)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X_all.shape[1]
    assert d == 14
    n = len(X_all)
    split = int(0.8 * n)
    X_tr, X_val = X_all[:split], X_all[split:]
    y_tr, y_val = y_all[:split], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_model = None
    for k in GRID["k"]:
        for lr in GRID["lr"]:
            for epochs in GRID["epochs"]:
                rng_local = np.random.default_rng(SEED)  # reset for each config
                w0, w, v = train_fm(X_tr, y_tr, k, lr, epochs, rng_local)
                acc = accuracy(X_val, y_val, w0, w, v)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, epochs)
                    best_model = (w0, w, v)
    print(f"Best: k={best_params[0]}, lr={best_params[1]}, epochs={best_params[2]}, val_acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on all data with best params
    k, lr, epochs = best_params
    rng_final = np.random.default_rng(SEED)
    w0, w, v = train_fm(X_all, y_all, k, lr, epochs, rng_final)

    # Write weights.bin
    magic = 0x464D5F31  # 'FM_1'
    C = 2
    out = struct.pack("<4I", magic, d, k, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for 14 byte fields, rank k.
 * ./infer weights.bin in.rec N
 * Each input record: 14 bytes. Output: 1 byte class (0 or 1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || C != 2 || k <= 0 || k > 32) { fprintf(stderr, "bad header dims\n"); return 3; }
    size_t expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(k * sizeof(float));
    float *sum_v2 = malloc(k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != (uint32_t)d) { fprintf(stderr, "item %ld len %u != %d\n", i, len, d); return 3; }
        memset(sum_v, 0, k * sizeof(float));
        memset(sum_v2, 0, k * sizeof(float));
        float lin = w0;
        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            lin += w[j * 256 + val];
            const float *vj = v + (j * 256 + val) * k;
            for (int u = 0; u < k; u++) {
                float vu = vj[u];
                sum_v[u] += vu;
                sum_v2[u] += vu * vu;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < k; u++) {
            float sv = sum_v[u];
            inter += 0.5f * (sv * sv - sum_v2[u]);
        }
        float logit = lin + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_v); free(sum_v2);
    return 0;
}
```