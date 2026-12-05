```hypothesis
We propose a Factorization Machine (FM) of degree 2 with a small latent dimension (K=4). FM captures pairwise feature interactions efficiently, which is important for tabular data like Adult where interactions (e.g., education × occupation) are predictive. The model is linear in the number of features and K, so inference is fast (O(d·K)). We expect it to beat label-linear (0.8524) in accuracy while keeping CPU cost low (similar to label-linear or slightly higher). If it does not exceed label-linear accuracy on dev, or if its cost is significantly higher, the hypothesis fails.
```

```python
"""Factorization Machine (degree 2) for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x464D3132, d, K, C; float32 w0; then per feature j:
  256 linear weights, 256*K latent vectors (row-major)."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning (last 20% of train.in in file order)
K_CHOICES = [2, 4, 8]
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS_TUNE = 15
EPOCHS_FULL = 30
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


def fm_forward(X, w0, lin, lat, K):
    """X: (n, d) uint8, lin: (d, 256), lat: (d, 256, K) -> logits (n,)"""
    n, d = X.shape
    logits = np.full(n, w0, dtype=np.float32)
    sum_v = np.zeros((n, K), dtype=np.float32)
    sum_v_sq = np.zeros((n, K), dtype=np.float32)
    for j in range(d):
        vals = X[:, j]
        logits += lin[j, vals]
        v = lat[j, vals]          # (n, K)
        sum_v += v
        sum_v_sq += v * v
    logits += 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
    return logits


def fm_backward(X, y, logits, w0, lin, lat, K, L2):
    """Compute gradients for one batch. Returns (g_w0, g_lin, g_lat)."""
    n, d = X.shape
    preds = sigmoid(logits)
    err = (preds - y).astype(np.float32)          # (n,)
    g_w0 = err.mean()
    g_lin = np.zeros_like(lin)
    g_lat = np.zeros_like(lat)
    # Recompute sum_v for each sample
    sum_v = np.zeros((n, K), dtype=np.float32)
    for j in range(d):
        vals = X[:, j]
        v = lat[j, vals]                          # (n, K)
        sum_v += v
    for j in range(d):
        vals = X[:, j]
        # linear gradient
        for val in range(256):
            mask = (vals == val)
            if np.any(mask):
                g_lin[j, val] = err[mask].mean()
        # latent gradient
        v_j = lat[j, vals]                        # (n, K)
        # g_lat[j, val, k] = mean_{i: X[i,j]=val} err_i * (sum_v[i,k] - v_j[i,k])
        for val in range(256):
            mask = (vals == val)
            if np.any(mask):
                g_lat[j, val] = np.mean(err[mask, None] * (sum_v[mask] - v_j[mask]), axis=0)
    # L2 regularization
    g_w0 += L2 * w0
    g_lin += L2 * lin
    g_lat += L2 * lat
    return g_w0, g_lin, g_lat


def train_fm(X_train, y_train, X_val, y_val, K, lr, l2, batch, epochs, rng):
    n, d = X_train.shape
    # Initialize parameters
    w0 = 0.0
    lin = np.zeros((d, 256), dtype=np.float32)
    lat = rng.uniform(-0.01, 0.01, (d, 256, K)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(lin), np.zeros_like(lin)
    m_lat, v_lat = np.zeros_like(lat), np.zeros_like(lat)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val_acc = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            Xb, yb = X_train[idx], y_train[idx]
            logits = fm_forward(Xb, w0, lin, lat, K)
            g_w0, g_lin, g_lat = fm_backward(Xb, yb, logits, w0, lin, lat, K, l2)
            t += 1
            # Adam updates
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            m_lat = beta1 * m_lat + (1 - beta1) * g_lat
            v_lat = beta2 * v_lat + (1 - beta2) * g_lat * g_lat
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            m_lin_hat = m_lin / (1 - beta1 ** t)
            v_lin_hat = v_lin / (1 - beta2 ** t)
            m_lat_hat = m_lat / (1 - beta1 ** t)
            v_lat_hat = v_lat / (1 - beta2 ** t)
            w0 -= lr * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            lin -= lr * m_lin_hat / (np.sqrt(v_lin_hat) + eps)
            lat -= lr * m_lat_hat / (np.sqrt(v_lat_hat) + eps)
        # Validation accuracy
        val_logits = fm_forward(X_val, w0, lin, lat, K)
        val_preds = (val_logits > 0).astype(np.int64)
        val_acc = (val_preds == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = (w0.copy(), lin.copy(), lat.copy())
    return best_val_acc, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2, "Only binary classification supported"
    n = len(X)
    n_train = int(0.8 * n)
    # Split in file order (last 20% for tuning)
    X_tr, y_tr = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    rng = np.random.default_rng(SEED)
    best_K = 4
    best_acc = -1.0
    best_params = None
    for K in K_CHOICES:
        # Use a deterministic sub-seed for each K
        sub_rng = np.random.default_rng(SEED + K)
        acc, params = train_fm(X_tr, y_tr, X_val, y_val, K, LR, L2, BATCH, EPOCHS_TUNE, sub_rng)
        if acc > best_acc:
            best_acc = acc
            best_K = K
            best_params = params
    # Retrain on full data with best K
    full_rng = np.random.default_rng(SEED + 1000 + best_K)
    _, final_params = train_fm(X, y, X_val, y_val, best_K, LR, L2, BATCH, EPOCHS_FULL, full_rng)
    w0, lin, lat = final_params

    # Write weights.bin
    MAGIC = 0x464D3132
    out = struct.pack("<4i", MAGIC, d, best_K, C)
    out += struct.pack("<f", w0)
    out += lin.astype("<f4").tobytes()
    out += lat.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2) inference for label tasks with byte features.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index 0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3132) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    /* Expected size: 16 (header) + 4 (w0) + d*256*4 (lin) + d*256*K*4 (lat) */
    long expected = 16 + 4 + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    float w0 = *ptr++;
    const float *lin = ptr; ptr += d * 256;
    const float *lat = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(K * sizeof(float));
    float *sum_v_sq = malloc(K * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float logit = w0;
        for (int kk = 0; kk < K; kk++) { sum_v[kk] = 0.0f; sum_v_sq[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            uint8_t val = xi[j];
            logit += lin[j * 256 + val];
            const float *v = lat + (j * 256 + val) * K;
            for (int kk = 0; kk < K; kk++) {
                float vv = v[kk];
                sum_v[kk] += vv;
                sum_v_sq[kk] += vv * vv;
            }
        }
        for (int kk = 0; kk < K; kk++) {
            logit += 0.5f * (sum_v[kk] * sum_v[kk] - sum_v_sq[kk]);
        }
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```