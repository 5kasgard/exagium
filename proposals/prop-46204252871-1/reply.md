```hypothesis
We propose "label-poly2", a linear model on degree-2 polynomial features: the 64 standardized pixel counts plus all 2080 pairwise products (including squares). Digit recognition benefits from pixel interactions (strokes, corners) that a linear model on raw pixels cannot capture. The model adds only ~2k features, keeping inference fast (≈2k multiply-adds per sample). If dev accuracy does not exceed 0.965, the interaction hypothesis fails for this dataset.
```

```python
"""label-poly2: linear model on degree-2 polynomial features (standardized pixels + all pairwise products).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: magic 0x504F4C59, d, D, C; float32 mean[d], std[d], W[D*C], b[C] (little-endian)."""
import json, math, struct, sys

import numpy as np

SEED, LR, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 64, 600000, 100
L2_GRID = [1e-4, 1e-3, 1e-2, 1e-1]  # tuned on last 20% of train.in


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def expand(X_std):
    """X_std: (n, d) float32 -> (n, D) float32 with D = d + d*(d+1)//2"""
    n, d = X_std.shape
    D = d + d * (d + 1) // 2
    X_exp = np.zeros((n, D), dtype=np.float32)
    X_exp[:, :d] = X_std
    idx = d
    for i in range(d):
        for j in range(i, d):
            X_exp[:, idx] = X_std[:, i] * X_std[:, j]
            idx += 1
    return X_exp


def train_eval(X_tr, y_tr, X_te, y_te, C, L2, rng, epochs):
    n, D = X_tr.shape
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_tr[idx], y_tr[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S, dtype=np.float32)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # eval
    S = X_te @ W + b
    pred = S.argmax(axis=1)
    return (pred == y_te).mean(), W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    n_tune = n // 5
    idx_tr = np.arange(n - n_tune)
    idx_te = np.arange(n - n_tune, n)

    rng = np.random.default_rng(SEED)

    # Standardize on full data for final training, but for tuning we standardize on train split only.
    # We'll do hyperparameter search on the tuning split.
    best_acc = -1.0
    best_L2 = L2_GRID[0]
    best_W = None
    best_b = None
    best_mean = None
    best_std = None

    for L2 in L2_GRID:
        # compute mean/std on train split
        mean = X[idx_tr].mean(axis=0).astype(np.float32)
        std = X[idx_tr].std(axis=0).astype(np.float32)
        std[std == 0] = 1.0
        X_std_tr = (X[idx_tr].astype(np.float32) - mean) / std
        X_std_te = (X[idx_te].astype(np.float32) - mean) / std
        X_exp_tr = expand(X_std_tr)
        X_exp_te = expand(X_std_te)
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(idx_tr)))
        acc, W, b = train_eval(X_exp_tr, y[idx_tr], X_exp_te, y[idx_te], C, L2, rng, epochs)
        if acc > best_acc:
            best_acc = acc
            best_L2 = L2
            best_W, best_b = W.copy(), b.copy()
            best_mean, best_std = mean.copy(), std.copy()

    # Retrain on full data with best L2
    mean_full = X.mean(axis=0).astype(np.float32)
    std_full = X.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    X_std_full = (X.astype(np.float32) - mean_full) / std_full
    X_exp_full = expand(X_std_full)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    _, W_final, b_final = train_eval(X_exp_full, y, X_exp_full, y, C, best_L2, rng, epochs)

    D = d + d * (d + 1) // 2
    magic = 0x504F4C59  # 'POLY'
    out = struct.pack("<4i", magic, d, D, C)
    out += best_mean.astype("<f4").tobytes()
    out += best_std.astype("<f4").tobytes()
    out += W_final.astype("<f4").tobytes()
    out += b_final.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes (pixels 0..16). Output: one byte class 0..9.
 * Weight format: magic 0x504F4C59, d, D, C; float32 mean[d], std[d], W[D*C], b[C] (little-endian). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x504F4C59) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L * (d + d + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 4);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *W    = ptr; ptr += (long)D * C;
    float *b    = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *std_buf = malloc(sizeof(float) * d);
    float *exp_buf = malloc(sizeof(float) * D);
    float *score   = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // standardize
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            float s = std[j];
            std_buf[j] = (v - mean[j]) / (s != 0.0f ? s : 1.0f);
        }

        // expand: first d are standardized, then pairwise products (i<=j)
        memcpy(exp_buf, std_buf, d * sizeof(float));
        int idx = d;
        for (int i1 = 0; i1 < d; i1++) {
            for (int i2 = i1; i2 < d; i2++) {
                exp_buf[idx++] = std_buf[i1] * std_buf[i2];
            }
        }

        // scores = exp_buf @ W + b
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int k2 = 0; k2 < D; k2++) {
            float ek = exp_buf[k2];
            const float *wk = W + (long)k2 * C;
            for (int c = 0; c < C; c++) score[c] += ek * wk[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wb); free(x); free(std_buf); free(exp_buf); free(score);
    return 0;
}
```