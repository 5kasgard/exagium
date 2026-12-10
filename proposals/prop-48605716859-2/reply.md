```hypothesis
We propose a factorization machine family "label-fm" that models pairwise feature interactions via low-rank latent vectors. On this tabular task with mixed ordinal/categorical features, FMs capture interactions that linear models miss, while remaining faster and smaller than GBDT. We tune latent dimension K on the last 20% of train.in; if dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-linear, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal as z-scored, categorical as one-hot over training values.
Trains FM with logistic loss, Adam, L2. Hyperparameter K chosen on last 20% of train.in.
Exported as per-byte lookup tables: int32 magic 0x464D5442, d, K, C; float32 w0; for each feature: linear[256], latent[256][K]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_GRID = [0.01, 0.03]
K_GRID = [4, 8, 16]
L2 = 1e-4
BATCH = 64
TUNE_EPOCHS = 20
FINAL_EPOCHS = 30
MAGIC = 0x464D5442  # 'BTMF'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encodings(X, types):
    """Return list of encoders: for ordinal (mean, std), for categorical (categories array)."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(("ordinal", mu, sd))
        else:
            vals = np.unique(X[:, j])
            enc.append(("categorical", vals))
    return enc

def expand(X, enc):
    """Expand X (n, d) to Z (n, k) and return Z, and feature_to_expanded mapping."""
    n, d = X.shape
    parts = []
    offsets = []
    off = 0
    for j, e in enumerate(enc):
        if e[0] == "ordinal":
            _, mu, sd = e
            col = ((X[:, j] - mu) / sd).astype(np.float32).reshape(-1, 1)
            parts.append(col)
            offsets.append((off, off + 1))
            off += 1
        else:
            _, vals = e
            m = len(vals)
            col = np.zeros((n, m), np.float32)
            idx = np.searchsorted(vals, X[:, j])
            mask = (idx < m) & (vals[idx] == X[:, j])
            col[np.arange(n)[mask], idx[mask]] = 1.0
            parts.append(col)
            offsets.append((off, off + m))
            off += m
    Z = np.concatenate(parts, axis=1)
    return Z, offsets

def fm_forward(z, w0, w, V, K):
    """z: (batch, k) -> scores (batch,)"""
    linear = z @ w
    inter = 0.0
    for f in range(K):
        Vf = V[:, f]
        zV = z @ Vf
        z2V2 = (z * z) @ (Vf * Vf)
        inter += zV * zV - z2V2
    return w0 + linear + 0.5 * inter

def fm_backward(z, y, w0, w, V, K, batch_size):
    """Compute gradients for w0, w, V."""
    scores = fm_forward(z, w0, w, V, K)
    p = 1.0 / (1.0 + np.exp(-scores))
    grad = (p - y) / batch_size  # (batch,)
    gw0 = grad.sum()
    gw = z.T @ grad
    gV = np.zeros_like(V)
    for f in range(K):
        Vf = V[:, f]
        zV = z @ Vf
        gV[:, f] = z.T @ (grad * zV) - (z * z).T @ (grad * Vf)
    return gw0, gw, gV

def train_fm(Z, y, K, lr, epochs, rng):
    n, k = Z.shape
    w0 = 0.0
    w = rng.uniform(-0.01, 0.01, k).astype(np.float32)
    V = rng.uniform(-0.01, 0.01, (k, K)).astype(np.float32)
    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_w0, v_w0 = 0.0, 0.0
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            gw0, gw, gV = fm_backward(z, yy, w0, w, V, K, len(idx))
            # L2
            gw += L2 * w
            gV += L2 * V
            t += 1
            # Adam updates
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= lr * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= lr * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)
    return w0, w, V

def evaluate(Z, y, w0, w, V, K):
    scores = fm_forward(Z, w0, w, V, K)
    preds = (scores > 0).astype(np.int64)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Build encodings on ALL training data (as per card: choose settings on tuning split, then train on all)
    enc = build_encodings(X, types)
    Z, offsets = expand(X, enc)
    n, k = Z.shape

    # Split: last 20% for tuning
    n_train = int(0.8 * n)
    train_idx = np.arange(n_train)
    val_idx = np.arange(n_train, n)

    best_acc = -1
    best_params = None
    best_model = None

    for K in K_GRID:
        for lr in LR_GRID:
            w0, w, V = train_fm(Z[train_idx], y[train_idx], K, lr, TUNE_EPOCHS, rng)
            acc = evaluate(Z[val_idx], y[val_idx], w0, w, V, K)
            if acc > best_acc:
                best_acc = acc
                best_params = (K, lr)
                best_model = (w0, w, V)

    K_best, lr_best = best_params
    # Retrain on all data
    w0, w, V = train_fm(Z, y, K_best, lr_best, FINAL_EPOCHS, rng)

    # Build per-byte lookup tables
    linear_tables = []  # list of (256,) float32
    latent_tables = []  # list of (256, K) float32
    for j, e in enumerate(enc):
        lin = np.zeros(256, np.float32)
        lat = np.zeros((256, K_best), np.float32)
        off_start, off_end = offsets[j]
        if e[0] == "ordinal":
            _, mu, sd = e
            for v in range(256):
                norm = (v - mu) / sd
                lin[v] = w[off_start] * norm
                lat[v] = V[off_start] * norm
        else:
            _, vals = e
            for v in range(256):
                idx = np.searchsorted(vals, v)
                if idx < len(vals) and vals[idx] == v:
                    lin[v] = w[off_start + idx]
                    lat[v] = V[off_start + idx]
        linear_tables.append(lin)
        latent_tables.append(lat)

    # Write weights.bin
    out = struct.pack("<4i", MAGIC, d, K_best, C)
    out += struct.pack("<f", w0)
    for j in range(d):
        out += linear_tables[j].astype("<f4").tobytes()
        out += latent_tables[j].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the class index (0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D5442) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad header\n"); return 3; }

    // Expected size: 16 (header) + 4 (w0) + d * (256*4 + 256*K*4)
    long expected = 16 + 4 + (long)d * 256 * 4 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wb + 16);
    float w0 = *ptr++;
    // Allocate feature tables: linear[d][256], latent[d][256][K]
    float **linear = malloc(d * sizeof(float *));
    float **latent = malloc(d * sizeof(float *));
    for (int j = 0; j < d; j++) {
        linear[j] = (float *)ptr; ptr += 256;
        latent[j] = (float *)ptr; ptr += 256 * K;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_f = malloc(K * sizeof(float));
    float *sum_sq_f = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear_sum = w0;
        for (int f = 0; f < K; f++) { sum_f[f] = 0.0f; sum_sq_f[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear_sum += linear[j][v];
            const float *lat = latent[j] + v * K;
            for (int f = 0; f < K; f++) {
                float lf = lat[f];
                sum_f[f] += lf;
                sum_sq_f[f] += lf * lf;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float s = sum_f[f];
            inter += s * s - sum_sq_f[f];
        }
        inter *= 0.5f;
        float score = linear_sum + inter;

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```