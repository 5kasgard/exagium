```hypothesis
We propose a polynomial logistic regression of degree 2 (family label-poly2). The 8x8 optdigits pixels have local correlations; pairwise products capture stroke intersections and curvatures that a linear model misses. With 2144 features (64 linear + 2080 quadratic) and L2 regularization, it should exceed linear accuracy (0.9613) while keeping inference cost low (~20k multiply-adds/item). If dev accuracy is not above 0.965, the feature expansion is insufficient for this task.
```
```python
"""Polynomial degree-2 logistic regression for fixed-size byte items (label-poly2).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: seed 1, single thread. Features: per-pixel z-scored, then all pairwise products (i<=j).
Adam lr 3e-3, L2 tuned on last 20% of train, minibatch 64, epochs min(100, ceil(600000 / n)).
Exported: magic 0x504F4C59, d, C, n_feat; float32 mean[d], std[d], weights[n_feat][C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 64, 600000, 100
L2_CANDIDATES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def expand_features(Z):  # Z: (n, d) normalized
    n, d = Z.shape
    # linear features
    lin = Z
    # quadratic features: i<=j
    quad = np.empty((n, d * (d + 1) // 2), dtype=np.float32)
    idx = 0
    for i in range(d):
        for j in range(i, d):
            quad[:, idx] = Z[:, i] * Z[:, j]
            idx += 1
    return np.concatenate([lin, quad], axis=1)

def train_logreg(X, y, C, l2, rng, epochs, batch):
    n, k = X.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            x, yy = X[idx], y[idx]
            # softmax gradient
            S = x @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [x.T @ g + l2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # split: last 20% for tuning
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # normalize on train split
    mu = X_train.mean(axis=0).astype(np.float64)
    sd = X_train.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z_train = ((X_train - mu) / sd).astype(np.float32)
    Z_tune = ((X_tune - mu) / sd).astype(np.float32)

    # expand features
    Z_train_exp = expand_features(Z_train)
    Z_tune_exp = expand_features(Z_tune)
    k_exp = Z_train_exp.shape[1]

    # hyperparameter search on tune split
    best_l2, best_acc = None, -1.0
    for l2 in L2_CANDIDATES:
        W, b = train_logreg(Z_train_exp, y_train, C, l2, rng,
                            min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx))), BATCH)
        # evaluate
        S = Z_tune_exp @ W + b
        pred = S.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc, best_l2 = acc, l2

    # retrain on full data with best l2
    mu_full = X.mean(axis=0).astype(np.float64)
    sd_full = X.std(axis=0).astype(np.float64)
    sd_full[sd_full == 0] = 1.0
    Z_full = ((X - mu_full) / sd_full).astype(np.float32)
    Z_full_exp = expand_features(Z_full)
    W_final, b_final = train_logreg(Z_full_exp, y, C, best_l2, rng,
                                    min(MAX_EPOCHS, math.ceil(SAMPLES / n)), BATCH)

    # save weights
    magic = 0x504F4C59  # "POLY"
    n_feat = k_exp
    header = struct.pack("<4i", magic, d, C, n_feat)
    out = header
    out += mu_full.astype("<f4").tobytes()
    out += sd_full.astype("<f4").tobytes()
    out += W_final.astype("<f4").tobytes()  # (n_feat, C) row-major
    out += b_final.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Polynomial degree-2 logistic regression (label-poly2) for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x504F4C59) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], n_feat = hd[3];
    if (d != 64 || C != 10 || n_feat != 2144) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    size_t expected = 16 + 4L * (2 * d + (long)n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W = std + d;           // [n_feat][C] row-major
    const float *bias = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }

        // linear + bias
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            const float *wj = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += zj * wj[c];
        }

        // quadratic: i<=j
        int feat_idx = d;
        for (int i = 0; i < d; i++) {
            for (int j = i; j < d; j++) {
                float prod = z[i] * z[j];
                const float *wq = W + (long)feat_idx * C;
                for (int c = 0; c < C; c++) scores[c] += prod * wq[c];
                feat_idx++;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```