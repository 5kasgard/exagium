```hypothesis
Family: label-fm (factorization machine with small embeddings). The Adult dataset has 14 features (mix of ordinal bins and categorical indices) with known pairwise interactions (e.g., education × occupation, marital-status × relationship). A factorization machine models all pairwise interactions via low-rank embeddings (k=4), capturing non-linearities that linear models miss while staying far cheaper than MLPs or GBDTs at inference. The model is trained with Adam on logistic loss, deterministic, and hyperparameter k is chosen on the tuning split (last 20% of train.in). If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-linear (≈700 Ir/item), the approach fails.
```

```python
"""Factorization machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only. Input: 14 bytes per record (ordinal bins or category indices).
Model: logit = w0 + Σ_j w[j][x_j] + ½ Σ_l ( (Σ_j v[j][x_j][l])² - Σ_j v[j][x_j][l]² ), k=2,4,8 chosen on tuning split.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n_train)). Exports magic 0x464D31, d, k, w0, w[d][256], v[d][256][k] as float32 LE."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_K = [2, 4, 8]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_fm(X, y, k, epochs, rng):
    n, d = X.shape
    w0 = 0.0
    w = np.zeros((d, 256), np.float32)
    v = (rng.normal(0, 0.01, (d, 256, k))).astype(np.float32)
    params = [w0, w, v]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)
            # forward
            w_sum = np.zeros(bs, np.float32)
            v_sum = np.zeros((bs, k), np.float32)
            v_sum_sq = np.zeros((bs, k), np.float32)
            for j in range(d):
                xj = xb[:, j]
                w_sum += w[j, xj]
                vj = v[j, xj]          # (bs, k)
                v_sum += vj
                v_sum_sq += vj * vj
            interaction = 0.5 * np.sum(v_sum * v_sum - v_sum_sq, axis=1)
            logits = w0 + w_sum + interaction
            probs = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = probs - yb    # (bs,)
            # gradients
            gw0 = grad_logit.mean()
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)
            for j in range(d):
                xj = xb[:, j]
                np.add.at(gw[j], xj, grad_logit)
                vj = v[j, xj]
                diff = v_sum - vj
                contrib = grad_logit[:, None] * diff
                np.add.at(gv[j], xj, contrib)
            gw /= bs; gv /= bs
            # L2
            gw += L2 * w
            gv += L2 * v
            grads = [gw0, gw, gv]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v_ = state[i]
                m *= 0.9; m += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            w0, w, v = params
    return w0, w, v

def accuracy(X, y, w0, w, v, k):
    n = X.shape[0]
    w_sum = np.zeros(n, np.float32)
    v_sum = np.zeros((n, k), np.float32)
    v_sum_sq = np.zeros((n, k), np.float32)
    for j in range(X.shape[1]):
        xj = X[:, j]
        w_sum += w[j, xj]
        vj = v[j, xj]
        v_sum += vj
        v_sum_sq += vj * vj
    interaction = 0.5 * np.sum(v_sum * v_sum - v_sum_sq, axis=1)
    logits = w0 + w_sum + interaction
    preds = (logits > 0).astype(np.int64)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    best_k, best_acc = CANDIDATE_K[0], -1.0
    for k in CANDIDATE_K:
        epochs_tr = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
        w0, w, v = train_fm(X_tr, y_tr, k, epochs_tr, rng)
        acc = accuracy(X_val, y_val, w0, w, v, k)
        if acc > best_acc:
            best_acc, best_k = acc, k
    # retrain on full data with best_k
    w0, w, v = train_fm(X, y, best_k, epochs_full, rng)
    # write weights: magic, d, k, w0, w (d*256), v (d*256*k) as float32 LE
    out = struct.pack("<4i", 0x464D31, d, best_k, 0)  # last int unused (C=2 implicit)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class (0 or 1).
 * Weights format: magic 0x464D31, int32 d, int32 k, int32 reserved, float32 w0,
 *   float32 w[d][256], float32 v[d][256][k] (all little-endian). */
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
    if (hd[0] != 0x464D31) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hd[1], k = hd[2];
    if (d != 14 || k < 1 || k > 8) { fprintf(stderr, "bad weights: d=%d k=%d\n", d, k); return 3; }
    size_t expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expected %zu\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v_sum = malloc(sizeof(float) * k);
    float *v_sum_sq = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = w0;
        for (int l = 0; l < k; l++) { v_sum[l] = 0.0f; v_sum_sq[l] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char xv = xi[j];
            logit += w[(long)j * 256 + xv];
            const float *vj = v + ((long)j * 256 + xv) * k;
            for (int l = 0; l < k; l++) {
                float val = vj[l];
                v_sum[l] += val;
                v_sum_sq[l] += val * val;
            }
        }
        float inter = 0.0f;
        for (int l = 0; l < k; l++) inter += v_sum[l] * v_sum[l] - v_sum_sq[l];
        logit += 0.5f * inter;
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```