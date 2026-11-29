```hypothesis
We propose a degree-2 polynomial logistic regression family ("label-poly2"). The 64 ordinal pixel counts in optdigits have spatial structure; pairwise interactions can capture simple shape features (strokes, corners) that linear models miss. With L2 regularization tuned on the 20% tuning split, this model should exceed label-linear's 96.1% dev accuracy while remaining fast (~2k features, ~20k multiply-adds per item). If dev accuracy does not improve over label-linear, the hypothesis fails.
```

```python
"""Polynomial logistic regression (degree 2) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses L2 and LR on last 20% of train.in, then trains on all.
Exports: magic 0x504F4C59, d, C, num_features; float32 mean[d], inv_std[d], W[num_features*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_GRID = [3e-3, 1e-3]
L2_GRID = [1e-4, 1e-3, 1e-2]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def poly_features(X, mean, inv_std):
    """X: (n, d) uint8 -> (n, d + d*(d+1)//2) float32"""
    n, d = X.shape
    Z = (X.astype(np.float64) - mean) * inv_std  # (n, d)
    nf = d + d * (d + 1) // 2
    out = np.empty((n, nf), dtype=np.float32)
    out[:, :d] = Z.astype(np.float32)
    idx = d
    for i in range(d):
        zi = Z[:, i]
        for j in range(i, d):
            out[:, idx] = (zi * Z[:, j]).astype(np.float32)
            idx += 1
    return out


def train_logistic(Z, y, C, lr, l2, batch, epochs, seed):
    n, nf = Z.shape
    rng = np.random.default_rng(seed)
    # Xavier init
    scale = math.sqrt(6.0 / (nf + C))
    W = (rng.uniform(-1, 1, (nf, C)) * scale).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            # forward
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)
            # gradients
            gW = z.T @ grad_logits + l2 * W
            gb = grad_logits.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def accuracy(Z, y, W, b):
    logits = Z @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    # Precompute mean/inv_std on full data for final model, but for grid search we use train split only
    best_acc = -1.0
    best_lr = LR_GRID[0]
    best_l2 = L2_GRID[0]

    for lr in LR_GRID:
        for l2 in L2_GRID:
            # compute stats on train split
            mean = X[train_idx].mean(axis=0).astype(np.float64)
            std = X[train_idx].std(axis=0).astype(np.float64)
            std[std == 0] = 1.0
            inv_std = 1.0 / std
            Z_train = poly_features(X[train_idx], mean, inv_std)
            Z_tune = poly_features(X[tune_idx], mean, inv_std)
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))
            W, b = train_logistic(Z_train, y[train_idx], C, lr, l2, BATCH, epochs, SEED)
            acc = accuracy(Z_tune, y[tune_idx], W, b)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_l2 = l2

    # Retrain on full data with best hyperparameters
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    inv_std = 1.0 / std
    Z_full = poly_features(X, mean, inv_std)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W, b = train_logistic(Z_full, y, C, best_lr, best_l2, BATCH, epochs, SEED)

    nf = d + d * (d + 1) // 2
    magic = 0x504F4C59  # 'POLY'
    out = struct.pack("<4i", magic, d, C, nf)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Polynomial logistic regression (degree 2) inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts). Output: one byte class (argmax). */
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
    if (hd[0] != 0x504F4C59) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2], nf = (int)hd[3];
    if (d <= 0 || C <= 0 || C > 256 || nf != d + d * (d + 1) / 2) {
        fprintf(stderr, "bad header dims\n"); return 3;
    }
    long expected = 16L + 4L * d + 4L * d + 4L * (long)nf * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + d;
    const float *W = inv_std + d;
    const float *b = W + (long)nf * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) * inv_std[j];
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        // linear terms
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            const float *wj = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += zj * wj[c];
        }
        // quadratic terms
        long idx = d;
        for (int j = 0; j < d; j++) {
            float zj = z[j];
            for (int k2 = j; k2 < d; k2++) {
                float prod = zj * z[k2];
                const float *wq = W + idx * C;
                for (int c = 0; c < C; c++) scores[c] += prod * wq[c];
                idx++;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```