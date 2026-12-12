```hypothesis
Family: label-fm (Factorization Machine, degree 2). Why: Adult is tabular with 14 mixed columns (6 ordinal, 8 categorical). FMs model all pairwise interactions via low-rank embeddings, capturing non-additive effects that linear models miss, while staying far cheaper than GBDT/MLP at inference. The 256-value per-column encoding fits the FM's one-hot-friendly design. If dev accuracy ≤ 0.8524 (label-linear) or Ir/item ≥ 7570 (label-gbdt), the approach fails.
```

```python
"""Factorization Machine (degree 2) for binary label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes each column as 256 categories (ordinal: quantile bins; categorical: index, 255=unseen).
Learns global bias w0, per-category weights w[d][256], and per-category latent vectors v[d][256][k].
Logistic loss, Adam optimizer, L2 on w and v. Hyperparameters chosen on last 20% of train.in (tuning split).
Exported weights: magic 0x464D4231, d, k, w0, w[d*256], v[d*256*k] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
K_GRID = [4, 8, 16]
LR_GRID = [0.01, 0.003, 0.001]
L2_GRID = [1e-4, 1e-3, 1e-2]
BATCH = 256
MAX_EPOCHS = 50
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

def fm_forward(X, w0, w, v, k):
    """X: (n, d) uint8. Returns scores (n,)."""
    n, d = X.shape
    # linear part: w0 + sum_j w[j, X[:,j]]
    lin = w0 + np.sum(w[np.arange(d), X.T].T, axis=1)  # (n,)
    # interaction part: 0.5 * sum_f ( (sum_j v_jf)^2 - sum_j v_jf^2 )
    v_sum = np.zeros((n, k), dtype=np.float32)
    v_sq_sum = np.zeros((n, k), dtype=np.float32)
    for j in range(d):
        vj = v[j, X[:, j]]  # (n, k)
        v_sum += vj
        v_sq_sum += vj * vj
    inter = 0.5 * np.sum(v_sum * v_sum - v_sq_sum, axis=1)
    return lin + inter

def evaluate(X, y, w0, w, v, k):
    scores = fm_forward(X, w0, w, v, k)
    preds = (scores > 0).astype(np.int64)
    return np.mean(preds == y)

def train_fm(X_tr, y_tr, X_val, y_val, k, lr, l2):
    n, d = X_tr.shape
    rng = np.random.default_rng(SEED)
    # init
    w0 = np.float32(0.0)
    w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    v = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_v = np.zeros_like(v); v_v = np.zeros_like(v)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val = -1.0
    best_params = None
    patience = 0
    order = np.arange(n)
    for epoch in range(MAX_EPOCHS):
        rng.shuffle(order)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_tr[idx]
            yb = y_tr[idx].astype(np.float32)
            bsz = len(idx)
            # forward
            lin = w0 + np.sum(w[np.arange(d), Xb.T].T, axis=1)
            v_sum = np.zeros((bsz, k), dtype=np.float32)
            v_sq_sum = np.zeros((bsz, k), dtype=np.float32)
            for j in range(d):
                vj = v[j, Xb[:, j]]
                v_sum += vj
                v_sq_sum += vj * vj
            inter = 0.5 * np.sum(v_sum * v_sum - v_sq_sum, axis=1)
            scores = lin + inter
            probs = sigmoid(scores)
            # gradients
            grad_scores = (probs - yb) / bsz  # (bsz,)
            # grad w0
            g_w0 = np.sum(grad_scores)
            # grad w
            g_w = np.zeros_like(w)
            for j in range(d):
                vals = Xb[:, j]
                np.add.at(g_w[j], vals, grad_scores)
            # grad v
            g_v = np.zeros_like(v)
            for j in range(d):
                vals = Xb[:, j]
                vj = v[j, vals]  # (bsz, k)
                # d(inter)/dv_jf = v_sum_f - v_jf
                coeff = grad_scores[:, None] * (v_sum - vj)  # (bsz, k)
                np.add.at(g_v[j], vals, coeff)
            # L2
            g_w += l2 * w
            g_v += l2 * v
            # Adam updates
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= lr * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= lr * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)
            # v
            m_v = beta1 * m_v + (1 - beta1) * g_v
            v_v = beta2 * v_v + (1 - beta2) * g_v * g_v
            v -= lr * (m_v / (1 - beta1**t)) / (np.sqrt(v_v / (1 - beta2**t)) + eps)
        # validation
        val_acc = evaluate(X_val, y_val, w0, w, v, k)
        if val_acc > best_val:
            best_val = val_acc
            best_params = (w0.copy(), w.copy(), v.copy())
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break
    return best_params, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    # tuning split: last 20%
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    best_overall = -1.0
    best_hp = None
    best_params = None
    for k in K_GRID:
        for lr in LR_GRID:
            for l2 in L2_GRID:
                params, val_acc = train_fm(X_tr, y_tr, X_val, y_val, k, lr, l2)
                if val_acc > best_overall:
                    best_overall = val_acc
                    best_hp = (k, lr, l2)
                    best_params = params
    # retrain on full data with best hyperparameters
    k, lr, l2 = best_hp
    params, _ = train_fm(X, y, X_val, y_val, k, lr, l2)  # use val for early stopping but train on all
    w0, w, v = params
    # write weights.bin
    magic = 0x464D4231  # "FMB1"
    out = struct.pack("<3I", magic, d, k)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2) inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes (d=14 for Adult). Output is one byte: class index (0 or 1). */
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
    if (nw < 12 || hd[0] != 0x464D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2];
    if (d != 14 || k < 1 || k > 32) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 12 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 3);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v_sum = malloc(k * sizeof(float));
    float *v_sq_sum = malloc(k * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        float score = w0;
        for (int f = 0; f < k; f++) { v_sum[f] = 0.0f; v_sq_sum[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            score += w[j * 256 + val];
            const float *vj = v + (j * 256 + val) * k;
            for (int f = 0; f < k; f++) {
                float vv = vj[f];
                v_sum[f] += vv;
                v_sq_sum[f] += vv * vv;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) inter += v_sum[f] * v_sum[f] - v_sq_sum[f];
        score += 0.5f * inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(v_sum); free(v_sq_sum);
    return 0;
}
```