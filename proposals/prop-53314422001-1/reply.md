```hypothesis
A binary Factorization Machine (FM) with low-rank pairwise interactions captures feature interactions more effectively than linear models while being much faster and smaller than GBT. On this tabular dataset with 14 categorical/binned features, a binary FM with embedding dimension 8 should achieve >0.866 accuracy at <1000 instructions/item. If validation accuracy on the tuning split does not exceed 0.86, the family is not competitive.
```

```python
"""Factorization Machine for binary tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic(0x464D3130), d, k, C, w0, w[d][256], v[d][256][k] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning on last 20% of train.in
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.003]
L2_CHOICES = [1e-4, 1e-5]
BATCH = 64
MAX_EPOCHS = 100
SAMPLES_PER_EPOCH = 600000  # max samples per epoch, like label-linear

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_score(X, w0, w, v, k):
    """X: (n, d) int64 indices. Returns (n,) float32 scores."""
    n, d = X.shape
    # linear part
    lin = w0 + np.sum(w[np.arange(d)[:, None], X.T], axis=0)  # (n,)
    # interaction part
    inter = np.zeros(n, dtype=np.float32)
    for f in range(k):
        vf = v[:, :, f]  # (d, 256)
        vals = vf[np.arange(d)[:, None], X.T]  # (d, n)
        sum_f = np.sum(vals, axis=0)
        sum_sq_f = np.sum(vals * vals, axis=0)
        inter += 0.5 * (sum_f * sum_f - sum_sq_f)
    return lin + inter

def train_fm(X, y, k, lr, l2, rng, n_epochs):
    n, d = X.shape
    # Initialize parameters
    w0 = np.float32(0.0)
    w = (rng.uniform(-0.01, 0.01, (d, 256)) * math.sqrt(6.0 / 256)).astype(np.float32)
    v = (rng.uniform(-0.01, 0.01, (d, 256, k)) * math.sqrt(6.0 / (256 * k))).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_v = np.zeros_like(v); v_v = np.zeros_like(v)
    t = 0
    for epoch in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]  # (bs, d)
            yb = y[idx]  # (bs,)
            bs = len(idx)
            # Forward
            # linear
            lin = w0 + np.sum(w[np.arange(d)[:, None], xb.T], axis=0)  # (bs,)
            # interaction
            inter = np.zeros(bs, dtype=np.float32)
            for f in range(k):
                vf = v[:, :, f]
                vals = vf[np.arange(d)[:, None], xb.T]  # (d, bs)
                sum_f = np.sum(vals, axis=0)
                sum_sq_f = np.sum(vals * vals, axis=0)
                inter += 0.5 * (sum_f * sum_f - sum_sq_f)
            score = lin + inter  # (bs,)
            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-score))
            grad = (p - yb).astype(np.float32)  # (bs,)
            # Gradients
            g_w0 = np.mean(grad)
            # linear weights gradient: for each feature j, value v, sum grad over samples where xb[:,j]==v
            g_w = np.zeros_like(w)
            for j in range(d):
                vals = xb[:, j]  # (bs,)
                np.add.at(g_w[j], vals, grad)
            g_w /= bs
            g_w += l2 * w
            # interaction weights gradient
            g_v = np.zeros_like(v)
            for f in range(k):
                vf = v[:, :, f]
                vals = vf[np.arange(d)[:, None], xb.T]  # (d, bs)
                sum_f = np.sum(vals, axis=0)  # (bs,)
                # derivative of 0.5*(sum^2 - sum_sq) w.r.t. vals[i] = sum_f - vals[i]
                for j in range(d):
                    deriv = (sum_f - vals[j])  # (bs,)
                    # multiply by grad and average over batch
                    g_v_j = (deriv * grad) / bs  # (bs,)
                    np.add.at(g_v[j, :, f], xb[:, j], g_v_j)
            g_v += l2 * v
            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= lr * m_hat / (np.sqrt(v_hat) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_hat_w = m_w / (1 - beta1 ** t)
            v_hat_w = v_w / (1 - beta2 ** t)
            w -= lr * m_hat_w / (np.sqrt(v_hat_w) + eps)
            # v
            m_v = beta1 * m_v + (1 - beta1) * g_v
            v_v = beta2 * v_v + (1 - beta2) * g_v * g_v
            m_hat_v = m_v / (1 - beta1 ** t)
            v_hat_v = v_v / (1 - beta2 ** t)
            v -= lr * m_hat_v / (np.sqrt(v_hat_v) + eps)
    return w0, w, v

def evaluate(X, y, w0, w, v, k):
    scores = fm_score(X, w0, w, v, k)
    preds = (scores > 0).astype(np.int64)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    X = X.astype(np.int64)  # avoid overflow in indexing
    # Split last 20% for tuning
    split = int(n * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_model = None
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES_PER_EPOCH / len(X_train)))
                w0, w, v = train_fm(X_train, y_train, k, lr, l2, rng, n_epochs)
                acc = evaluate(X_val, y_val, w0, w, v, k)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_model = (w0, w, v)
    # Retrain on full data with best params
    k, lr, l2 = best_params
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES_PER_EPOCH / n))
    w0, w, v = train_fm(X, y, k, lr, l2, rng, n_epochs)
    # Write weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D3130, d, k, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary classification.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class index (0 or 1). */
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
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], k = (int)hd[2], C = (int)hd[3];
    if (C != 2 || d != 14 || k <= 0 || k > 32) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(wb + 16);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float score = w0;
        // linear part
        for (int j = 0; j < d; j++) {
            score += w[j * 256 + xi[j]];
        }
        // interaction part
        for (int f = 0; f < k; f++) {
            float sum_f = 0.0f, sum_sq_f = 0.0f;
            for (int j = 0; j < d; j++) {
                float val = v[((long)j * 256 + xi[j]) * k + f];
                sum_f += val;
                sum_sq_f += val * val;
            }
            score += 0.5f * (sum_f * sum_f - sum_sq_f);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```