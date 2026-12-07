```hypothesis
Family: label-poly2 (polynomial logistic regression degree 2 on normalized pixels).
Why: Digits require modeling pairwise pixel interactions (strokes, loops) which a linear model misses.
A degree-2 polynomial adds all 2016 pairwise products to the 64 linear features, still small enough for fast CPU inference.
Failure: If dev accuracy does not exceed label-linear (0.9613) or inference cost per item grows >5× without accuracy gain.
```

```python
"""label-poly2: polynomial logistic regression (degree 2) on z-scored pixels.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.
Exports: magic 0x504F4C32, d, C, num_feat; float32 mean[d], std[d], W[num_feat][C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# hyperparameter grid for tuning split
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3, 1e-2]
BATCH = 64
MAX_EPOCHS_TUNE = 30
MAX_EPOCHS_FULL = 100
SAMPLES = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def poly_expand(Z):
    """Z: (n, d) float32 -> (n, d + d*(d+1)//2) float32"""
    n, d = Z.shape
    num_feat = d + d * (d + 1) // 2
    P = np.empty((n, num_feat), dtype=np.float32)
    P[:, :d] = Z
    idx = d
    for i in range(d):
        for j in range(i, d):
            P[:, idx] = Z[:, i] * Z[:, j]
            idx += 1
    return P


def train_logreg(P, y, C, lr, l2, epochs, rng):
    n, k = P.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = P[idx], y[idx]
            # softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + l2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def accuracy(P, y, W, b):
    logits = P @ W + b
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # split: last 20% for tuning
    split = int(n * 0.8)
    idx_all = np.arange(n)
    idx_train, idx_tune = idx_all[:split], idx_all[split:]

    # normalization on full train (as per card: choose settings on tuning split, then train on all)
    # but we need mean/std from training portion only for tuning? We'll compute on full train for final model.
    # For tuning, we compute mean/std on idx_train.
    mu = X[idx_train].mean(axis=0).astype(np.float64)
    sd = X[idx_train].std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z_train = ((X[idx_train] - mu) / sd).astype(np.float32)
    Z_tune = ((X[idx_tune] - mu) / sd).astype(np.float32)
    P_train = poly_expand(Z_train)
    P_tune = poly_expand(Z_tune)
    y_train, y_tune = y[idx_train], y[idx_tune]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_lr, best_l2 = LR_GRID[0], L2_GRID[0]
    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_logreg(P_train, y_train, C, lr, l2, MAX_EPOCHS_TUNE, rng)
            acc = accuracy(P_tune, y_tune, W, b)
            if acc > best_acc:
                best_acc = acc
                best_lr, best_l2 = lr, l2

    # retrain on full data with best hyperparameters
    mu_full = X.mean(axis=0).astype(np.float64)
    sd_full = X.std(axis=0).astype(np.float64)
    sd_full[sd_full == 0] = 1.0
    Z_full = ((X - mu_full) / sd_full).astype(np.float32)
    P_full = poly_expand(Z_full)
    rng = np.random.default_rng(SEED)  # reset seed for deterministic final training
    W, b = train_logreg(P_full, y, C, best_lr, best_l2, MAX_EPOCHS_FULL, rng)

    num_feat = d + d * (d + 1) // 2
    MAGIC = 0x504F4C32  # "POL2"
    out = struct.pack("<4i", MAGIC, d, C, num_feat)
    out += mu_full.astype(np.float32).tobytes()
    out += sd_full.astype(np.float32).tobytes()
    out += W.astype("<f4").tobytes()  # row-major: num_feat x C
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output: one byte class 0..9.
 * Weights format: magic(0x504F4C32), d, C, num_feat; float32 mean[d], std[d], W[num_feat][C], bias[C].
 * Computes z = (x - mean)/std, then linear + all pairwise products, then linear classification. */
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
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], num_feat = hd[3];
    if (d != 64 || C != 10 || num_feat != 64 + 64*65/2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 16L + 4L * (2L*d + (long)num_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W = std + d;
    const float *bias = W + (long)num_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64];
    float scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        // linear features
        for (int j = 0; j < d; j++) {
            float val = z[j];
            const float *w = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += val * w[c];
        }

        // quadratic features (i <= j)
        long feat_idx = d;
        for (int i = 0; i < d; i++) {
            for (int j = i; j < d; j++) {
                float val = z[i] * z[j];
                const float *w = W + feat_idx * C;
                for (int c = 0; c < C; c++) scores[c] += val * w[c];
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