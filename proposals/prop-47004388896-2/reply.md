```hypothesis
Factorization Machine (FM) with low-rank embeddings for pairwise feature interactions.
Adult has mixed ordinal/categorical features where interactions (e.g., education×occupation) are known to matter.
FM captures all pairwise interactions with O(d·k) params (d=14, k=8) instead of O(d²), keeping inference fast.
If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds ~1000 Ir/item, the family is not justified.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. Uses Adam with L2, tunes k,lr,l2 on last 20% of train.in,
then retrains on full train.in. Exports: magic 0x464D31, d, k, C, w0, w[d*256], V[d*256*k] (float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 256
MAX_EPOCHS_GRID = 15
MAX_EPOCHS_FULL = 30
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.005]
L2_CHOICES = [1e-4, 1e-5]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(idx, w0, w, V, k):
    # idx: (B, d) int
    B, d = idx.shape
    w_batch = w[idx]                       # (B, d)
    V_batch = V[idx]                       # (B, d, k)
    linear = w0 + w_batch.sum(axis=1)      # (B,)
    sum_V = V_batch.sum(axis=1)            # (B, k)
    sum_V2 = (V_batch ** 2).sum(axis=1)    # (B, k)
    inter = 0.5 * ((sum_V ** 2 - sum_V2).sum(axis=1))
    return linear + inter                  # (B,)

def fm_backward(idx, y, logit, w0, w, V, k, l2):
    B, d = idx.shape
    p = sigmoid(logit)
    g = p - y                              # (B,)
    # gradients
    grad_w0 = g.sum()
    grad_w = np.zeros_like(w)
    np.add.at(grad_w, idx.ravel(), np.repeat(g, d))
    grad_w += l2 * w

    w_batch = w[idx]                       # (B, d)
    V_batch = V[idx]                       # (B, d, k)
    sum_V = V_batch.sum(axis=1)            # (B, k)
    # term for V: g_i * (sum_V_i - V_ij)  for each j
    term = g[:, None, None] * (sum_V[:, None, :] - V_batch)  # (B, d, k)
    grad_V = np.zeros_like(V)
    np.add.at(grad_V, idx.ravel(), term.reshape(-1, k))
    grad_V += l2 * V
    return grad_w0, grad_w, grad_V

def train_fm(X_idx, y, d, k, lr, l2, epochs, rng):
    n = X_idx.shape[0]
    w0 = 0.0
    w = rng.normal(0, 0.01, size=(d * 256,)).astype(np.float32)
    V = rng.normal(0, 0.01, size=(d * 256, k)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi, yi = X_idx[idx], y[idx]
            logit = fm_forward(xi, w0, w, V, k)
            gw0, gw, gV = fm_backward(xi, yi, logit, w0, w, V, k, l2)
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

def eval_acc(X_idx, y, w0, w, V, k):
    logit = fm_forward(X_idx, w0, w, V, k)
    pred = (logit > 0).astype(np.int64)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_idx.shape[0] = X_bytes.shape[0]
    # convert to global indices: feature j value v -> j*256 + v
    X_idx = X_bytes.astype(np.int32)
    X_idx += (np.arange(d, dtype=np.int32) * 256)

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_va = X_idx[:split], X_idx[split:]
    y_tr, y_va = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_params = -1, None, None
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                params = train_fm(X_tr, y_tr, d, k, lr, l2, MAX_EPOCHS_GRID, np.random.default_rng(SEED))
                acc = eval_acc(X_va, y_va, *params, k)
                if acc > best_acc:
                    best_acc, best_cfg, best_params = acc, (k, lr, l2), params
    print(f"Best tuning acc {best_acc:.4f} with k={best_cfg[0]}, lr={best_cfg[1]}, l2={best_cfg[2]}", file=sys.stderr)

    # retrain on full data
    k, lr, l2 = best_cfg
    w0, w, V = train_fm(X_idx, y, d, k, lr, l2, MAX_EPOCHS_FULL, np.random.default_rng(SEED))

    # export
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d=14). Output: one byte class index (0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k <= 0) { fprintf(stderr, "bad weights: dims\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * k * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expected %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (size_t)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * k);
    float *sum_V2 = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float logit = w0;
        memset(sum_V, 0, k * sizeof(float));
        memset(sum_V2, 0, k * sizeof(float));

        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            logit += w[idx];
            const float *v = V + (size_t)idx * k;
            for (int f = 0; f < k; f++) {
                float val = v[f];
                sum_V[f] += val;
                sum_V2[f] += val * val;
            }
        }
        for (int f = 0; f < k; f++) logit += 0.5f * (sum_V[f] * sum_V[f] - sum_V2[f]);

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```