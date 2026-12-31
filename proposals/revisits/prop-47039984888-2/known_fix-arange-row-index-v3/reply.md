```hypothesis
Factorization Machine (FM) with per-category embeddings captures pairwise feature interactions efficiently. 
Adult has 14 mixed ordinal/categorical features; FM's O(d*k) inference (d=14, k=8) is fast and often beats linear models on tabular data. 
If dev accuracy ≤ 0.8524 or inference cost ≥ 2× label-linear, the approach fails.
```

```python
"""Factorization Machine for tabular classification: 
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Trains on 80% train, tunes on last 20%, then retrains on all.
Exports: magic 0x464D3132, d, k, C, w0, W_lin[d][256], V[d][256][k] (float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.03, 0.1]
L2_CHOICES = [1e-4, 1e-3, 1e-2]
EPOCHS_TUNE = 20
EPOCHS_FULL = 50
BATCH = 256
VALID_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fm_forward(X, w0, W_lin, V, k):
    """X: (B, d) uint8 category indices. Returns logits (B,)."""
    B, d = X.shape
    lin = np.full(B, w0, dtype=np.float32)
    sum_v = np.zeros((B, k), dtype=np.float32)
    sum_v_sq = np.zeros((B, k), dtype=np.float32)
    for j in range(d):
        cat = X[:, j]
        lin += W_lin[j, cat]
        v = V[j, cat]  # (B, k)
        sum_v += v
        sum_v_sq += v * v
    inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
    return lin + inter


def train_fm(X_tr, y_tr, X_val, y_val, k, lr, l2, epochs, rng):
    n, d = X_tr.shape
    # Initialize parameters
    w0 = 0.0
    W_lin = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, k)).astype(np.float32)
    # Adam state
    params = [w0, W_lin, V]
    shapes = [(), W_lin.shape, V.shape]
    m = [np.zeros(s, np.float32) for s in shapes]
    v = [np.zeros(s, np.float32) for s in shapes]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    best_val_acc = -1.0
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X_tr[idx]
            yb = y_tr[idx]
            B = len(yb)
            # Forward
            cat = Xb  # (B, d)
            lin = w0 + np.sum(W_lin[np.arange(d), cat.T].T, axis=1)  # (B,)
            sum_v = np.zeros((B, k), np.float32)
            sum_v_sq = np.zeros((B, k), np.float32)
            V_j_cat = [V[j, cat[:, j]] for j in range(d)]  # list of (B,k)
            for vj in V_j_cat:
                sum_v += vj
                sum_v_sq += vj * vj
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
            logit = lin + inter
            p = sigmoid(logit)
            grad_logit = p - yb  # (B,)
            # Gradients
            g_w0 = grad_logit.mean()
            g_W_lin = np.zeros_like(W_lin)
            g_V = np.zeros_like(V)
            for j in range(d):
                c = cat[:, j]
                # linear gradient
                np.add.at(g_W_lin[j], c, grad_logit)
                g_W_lin[j] /= B
                # embedding gradient
                vj = V_j_cat[j]
                g_vj = grad_logit[:, None] * (sum_v - vj) / B
                np.add.at(g_V[j], c, g_vj)
            # L2 regularization
            g_w0 += l2 * w0
            g_W_lin += l2 * W_lin
            g_V += l2 * V
            # Adam update
            t += 1
            grads = [g_w0, g_W_lin, g_V]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
            w0, W_lin, V = params[0], params[1], params[2]
        # Validation
        logit_val = fm_forward(X_val, w0, W_lin, V, k)
        pred_val = (logit_val > 0).astype(np.int64)
        val_acc = accuracy(y_val, pred_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = (w0.copy(), W_lin.copy(), V.copy())
    return best_params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(n * (1 - VALID_FRAC))
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_score = -1
    best_cfg = None
    best_params = None
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                params, val_acc = train_fm(X_tr, y_tr, X_val, y_val, k, lr, l2, EPOCHS_TUNE, rng)
                if val_acc > best_score:
                    best_score = val_acc
                    best_cfg = (k, lr, l2)
                    best_params = params
    print(f"Best config: k={best_cfg[0]}, lr={best_cfg[1]}, l2={best_cfg[2]}, val_acc={best_score:.4f}", file=sys.stderr)
    # Retrain on full data
    k, lr, l2 = best_cfg
    rng_full = np.random.default_rng(SEED)
    final_params, _ = train_fm(X, y, X_val[:1], y_val[:1], k, lr, l2, EPOCHS_FULL, rng_full)
    w0, W_lin, V = final_params
    # Write weights
    magic = 0x464D3132  # 'FM12'
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", w0)
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record: d bytes (categories 0..255). Output: one byte class (0/1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x464D3132) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t d = *(int32_t*)(wb+4);
    int32_t k = *(int32_t*)(wb+8);
    int32_t C = *(int32_t*)(wb+12);
    if (C != 2 || d <= 0 || k <= 0 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    float w0 = *(float*)(wb+16);
    const float *W_lin = (const float*)(wb + 20);
    const float *V = W_lin + (long)d * 256;
    long expected = 20 + (long)d * 256 * (1 + k) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = (float*)malloc(k * sizeof(float));
    float *sum_v_sq = (float*)malloc(k * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float lin = w0;
        for (int m = 0; m < k; m++) { sum_v[m] = 0.0f; sum_v_sq[m] = 0.0f; }
        for (int j = 0; j < d; j++) {
            uint8_t cat = xi[j];
            lin += W_lin[(long)j * 256 + cat];
            const float *v = V + ((long)j * 256 + cat) * k;
            for (int m = 0; m < k; m++) {
                float val = v[m];
                sum_v[m] += val;
                sum_v_sq[m] += val * val;
            }
        }
        float inter = 0.0f;
        for (int m = 0; m < k; m++) inter += sum_v[m] * sum_v[m] - sum_v_sq[m];
        inter *= 0.5f;
        float logit = lin + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```