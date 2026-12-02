```hypothesis
Factorization Machines (FM) capture pairwise feature interactions via low-rank embeddings, which are known to be effective on tabular data like Adult where combinations (e.g., education × occupation) matter. The model adds only O(k·d) parameters and inference cost (k=8, d=14) so it should beat linear accuracy while staying fast. If dev accuracy does not exceed label-linear (0.8524), the task may not benefit from interactions or the embedding rank is too small.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes each byte column as a field with 256 values; learns per-field bias and k-dim embedding.
Trains with Adam on binary cross-entropy, tunes k on last 20% of train.in, then retrains on all.
Exports: magic 0x464D0001, d, k, C=2; float32 w0, W[d*256], V[d*256*k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.03
L2 = 1e-5
BATCH = 256
EPOCHS = 30
K_CANDIDATES = [4, 8, 16]  # tuned on validation split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fm_forward(X, w0, W, V, k):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    # linear part
    lin = w0 + np.sum(W[np.arange(d), X], axis=1)  # W is (d, 256)
    # FM part
    sum_f = np.zeros((n, k), dtype=np.float32)
    sum_sq_f = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        v = V[j, X[:, j], :]  # (n, k)
        sum_f += v
        sum_sq_f += v * v
    fm = 0.5 * np.sum(sum_f * sum_f - sum_sq_f, axis=1)
    return lin + fm


def train_fm(X_tr, y_tr, X_val, y_val, k, rng):
    n, d = X_tr.shape
    # init
    w0 = np.float32(0.0)
    W = np.zeros((d, 256), dtype=np.float32)
    V = rng.uniform(-0.01, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val_acc, best_params = -1.0, None
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            t += 1
            # forward
            logits = fm_forward(xb, w0, W, V, k)
            p = sigmoid(logits)
            # gradient of BCE w.r.t logits
            grad_logits = (p - yb).astype(np.float32) / len(yb)  # (B,)
            # linear gradients
            g_w0 = np.sum(grad_logits)
            g_W = np.zeros_like(W)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_W[j], vals, grad_logits)
            # FM gradients
            sum_f = np.zeros((len(yb), k), dtype=np.float32)
            for j in range(d):
                sum_f += V[j, xb[:, j], :]
            g_V = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                v_j = V[j, vals, :]  # (B, k)
                # d(fm)/dV = (sum_f - v_j) * grad_logits[:, None]
                g = (sum_f - v_j) * grad_logits[:, None]
                np.add.at(g_V[j], vals, g)
            # L2 regularization
            g_W += L2 * W
            g_V += L2 * V
            # Adam updates
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * (g_w0 * g_w0)
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * (g_W * g_W)
            W -= LR * (m_W / (1 - beta1 ** t)) / (np.sqrt(v_W / (1 - beta2 ** t)) + eps)
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * (g_V * g_V)
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)
        # validation accuracy
        val_logits = fm_forward(X_val, w0, W, V, k)
        val_pred = (val_logits > 0).astype(np.int64)
        val_acc = np.mean(val_pred == y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = (w0.copy(), W.copy(), V.copy())
    return best_params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = len(X)
    split = n - n // 5  # last 20% for tuning
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_k, best_val = -1, -1.0
    best_all = None
    for k in K_CANDIDATES:
        params, val_acc = train_fm(X_tr, y_tr, X_val, y_val, k, rng)
        if val_acc > best_val:
            best_val = val_acc
            best_k = k
            best_all = params
    # retrain on full data with best_k
    print(f"chosen k={best_k} val_acc={best_val:.4f}", file=sys.stderr)
    w0, W, V = train_fm(X, y, X_val, y_val, best_k, rng)[0]  # reuse validation for early stopping not needed
    # export
    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, best_k, C)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index (0 or 1).
 * Weights format: magic 0x464D0001, int32 d, int32 k, int32 C(=2);
 * float32 w0, W[d*256], V[d*256*k] (all little-endian). */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k <= 0 || d <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1L + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_f = calloc(k, sizeof(float));
    float *sum_sq_f = calloc(k, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = w0;
        for (int f = 0; f < k; f++) { sum_f[f] = 0.0f; sum_sq_f[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            score += W[(long)j * 256 + v];
            const float *vj = V + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float e = vj[f];
                sum_f[f] += e;
                sum_sq_f[f] += e * e;
            }
        }
        for (int f = 0; f < k; f++) {
            score += 0.5f * (sum_f[f] * sum_f[f] - sum_sq_f[f]);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```