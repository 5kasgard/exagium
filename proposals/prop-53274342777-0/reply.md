```hypothesis
Field-aware Factorization Machine (FFM) learns a separate embedding per feature-value per field, capturing asymmetric interactions (e.g., education×occupation ≠ occupation×education) that standard FM conflates. Adult's 14 mixed-type features benefit from this expressivity while the O(d²K) inference (d=14, K=4 → ~378 multiply-adds) stays far below GBDT's 7570 Ir/item. Failure: dev accuracy ≤ 0.8664 at > 5000 Ir/item.
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameter grid searched on tuning split (last 20% of train.in)
GRID = [
    {"K": 2, "LR": 0.1, "L2": 1e-4, "EPOCHS": 50, "BATCH": 256},
    {"K": 4, "LR": 0.05, "L2": 1e-4, "EPOCHS": 50, "BATCH": 256},
    {"K": 8, "LR": 0.02, "L2": 1e-4, "EPOCHS": 50, "BATCH": 256},
    {"K": 4, "LR": 0.05, "L2": 1e-3, "EPOCHS": 50, "BATCH": 256},
    {"K": 4, "LR": 0.02, "L2": 1e-4, "EPOCHS": 50, "BATCH": 512},
]
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def train_ffm(X, y, d, K, lr, l2, epochs, batch, rng, verbose=False):
    n = X.shape[0]
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), np.float32)
    v = rng.uniform(-0.01, 0.01, (d, 256, d, K)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb = X[idx]          # (B, d) uint8
            yb = y[idx]          # (B,) int64
            B = xb.shape[0]

            # forward
            logits = w0 + np.sum(w[np.arange(d), xb.T], axis=0)  # (B,)
            for j in range(d):
                for k in range(j + 1, d):
                    v_jk = v[j, xb[:, j], k, :]   # (B, K)
                    v_kj = v[k, xb[:, k], j, :]   # (B, K)
                    logits += np.sum(v_jk * v_kj, axis=1)

            p = sigmoid(logits)
            grad = (p - yb).astype(np.float32)    # (B,)

            # backward
            g_w0 = grad.mean()
            g_w = np.zeros_like(w)
            g_v = np.zeros_like(v)

            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_w[j], vals, grad)
                for k in range(j + 1, d):
                    v_kj = v[k, xb[:, k], j, :]   # (B, K)
                    g_v_jk = grad[:, None] * v_kj
                    np.add.at(g_v[j, :, k, :], vals, g_v_jk)

                    v_jk = v[j, xb[:, j], k, :]   # (B, K)
                    vals_k = xb[:, k]
                    g_v_kj = grad[:, None] * v_jk
                    np.add.at(g_v[k, :, j, :], vals_k, g_v_kj)

            # L2 regularization
            g_w += l2 * w
            g_v += l2 * v

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= lr * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # v
            m_v = beta1 * m_v + (1 - beta1) * g_v
            v_v = beta2 * v_v + (1 - beta2) * g_v * g_v
            v -= lr * (m_v / (1 - beta1 ** t)) / (np.sqrt(v_v / (1 - beta2 ** t)) + eps)

    return w0, w, v

def eval_ffm(X, y, w0, w, v, d, K):
    n = X.shape[0]
    logits = w0 + np.sum(w[np.arange(d), X.T], axis=0)
    for j in range(d):
        for k in range(j + 1, d):
            logits += np.sum(v[j, X[:, j], k, :] * v[k, X[:, k], j, :], axis=1)
    pred = (logits > 0).astype(np.int64)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    n = X.shape[0]

    # tuning split: last 20% in file order
    n_tune = int(0.2 * n)
    X_tr, X_va = X[:-n_tune], X[-n_tune:]
    y_tr, y_va = y[:-n_tune], y[-n_tune:]

    best_acc, best_cfg, best_params = -1.0, None, None
    base_rng = np.random.default_rng(SEED)

    for i, cfg in enumerate(GRID):
        rng = np.random.default_rng(SEED + i + 1)
        w0, w, v = train_ffm(X_tr, y_tr, d, **cfg, rng=rng)
        acc = eval_ffm(X_va, y_va, w0, w, v, d, cfg["K"])
        if acc > best_acc:
            best_acc, best_cfg, best_params = acc, cfg, (w0, w, v)

    # retrain on all data with best config
    rng = np.random.default_rng(SEED + 999)
    w0, w, v = train_ffm(X, y, d, **best_cfg, rng=rng)

    # export weights: magic, d, K, C; then w0, w[d][256], v[d][256][d][K]
    magic = 0x46464D31  # 'FFM1' little-endian
    C = 2
    header = struct.pack("<4i", magic, d, best_cfg["K"], C)
    payload = (
        np.array([w0], dtype=np.float32).tobytes() +
        w.astype("<f4").tobytes() +
        v.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + payload)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x46464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K <= 0 || K > 32) { fprintf(stderr, "bad header dims\n"); return 3; }

    size_t n_floats = 1 + (size_t)d * 256 + (size_t)d * 256 * d * K;
    long expected = 16 + 4L * n_floats;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + (size_t)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char pred;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = w0;
        for (int j = 0; j < d; j++) logit += w[(size_t)j * 256 + xi[j]];

        for (int j = 0; j < d; j++) {
            const float *v_j = v + ((size_t)j * 256 + xi[j]) * d * K;
            for (int kk = j + 1; kk < d; kk++) {
                const float *v_k = v + ((size_t)kk * 256 + xi[kk]) * d * K;
                float sum = 0.0f;
                for (int f = 0; f < K; f++) sum += v_j[kk * K + f] * v_k[j * K + f];
                logit += sum;
            }
        }
        pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```