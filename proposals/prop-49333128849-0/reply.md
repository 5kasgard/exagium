```hypothesis
We propose label-poly2: a degree-2 polynomial logistic regression with per-pixel z-scoring.
Pixel correlations in 8x8 digits are captured by pairwise products, giving richer features than linear.
It should exceed label-linear (0.9613) and approach label-mlp16 (0.9770) with only a 2145×10 weight matrix
and no hidden layer. If dev accuracy stays below 0.96, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 3e-3, 1e-4, 64, 100
PATIENCE = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def expand(Z, d, pair_idx):
    """Z: (n, d) normalized. Returns (n, F) with F = 1 + d + d*(d+1)//2."""
    n = Z.shape[0]
    F = 1 + d + len(pair_idx)
    Phi = np.empty((n, F), dtype=np.float32)
    Phi[:, 0] = 1.0                     # bias
    Phi[:, 1:1+d] = Z                   # linear
    for k, (i, j) in enumerate(pair_idx):
        Phi[:, 1+d+k] = Z[:, i] * Z[:, j]
    return Phi

def softmax_grad(logits, y, C):
    """logits (n, C), y (n,) -> gradient of loss w.r.t logits: (n, C)"""
    n = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n

def accuracy(scores, y):
    return np.mean(np.argmax(scores, axis=1) == y)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_bytes.shape[0]

    # tuning split: last 20% in file order
    split = int(0.8 * n)
    idx_tr, idx_val = np.arange(split), np.arange(split, n)
    X_tr, y_tr = X_bytes[idx_tr], y[idx_tr]
    X_val, y_val = X_bytes[idx_val], y[idx_val]

    # per-byte normalization on training split
    rng = np.random.default_rng(SEED)
    mu = X_tr.mean(axis=0).astype(np.float64)
    sigma = X_tr.std(axis=0).astype(np.float64)
    sigma[sigma == 0] = 1.0

    def normalize(X):
        return ((X.astype(np.float64) - mu) / sigma).astype(np.float32)

    Z_tr = normalize(X_tr)
    Z_val = normalize(X_val)

    # pairwise indices (upper triangular including diagonal)
    pair_idx = [(i, j) for i in range(d) for j in range(i, d)]
    F = 1 + d + len(pair_idx)

    Phi_tr = expand(Z_tr, d, pair_idx)
    Phi_val = expand(Z_val, d, pair_idx)

    # hyperparameter search (fixed grid, could be extended)
    best_val_acc = -1.0
    best_epoch = 0
    best_W = None

    # We'll train once with early stopping on validation
    W = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0
    no_improve = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(y_tr))
        for s in range(0, len(y_tr), BATCH):
            idx = order[s:s+BATCH]
            phi, yy = Phi_tr[idx], y_tr[idx]
            logits = phi @ W
            grad_logits = softmax_grad(logits, yy, C)
            grad_W = phi.T @ grad_logits + L2 * W
            t += 1
            m = 0.9 * m + 0.1 * grad_W
            v = 0.999 * v + 0.001 * grad_W * grad_W
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        val_scores = Phi_val @ W
        val_acc = accuracy(val_scores, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_W = W.copy()
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= PATIENCE:
            break

    # retrain on full data for best_epoch epochs
    Z_all = normalize(X_bytes)
    Phi_all = expand(Z_all, d, pair_idx)
    W = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    t = 0
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            phi, yy = Phi_all[idx], y[idx]
            logits = phi @ W
            grad_logits = softmax_grad(logits, yy, C)
            grad_W = phi.T @ grad_logits + L2 * W
            t += 1
            m = 0.9 * m + 0.1 * grad_W
            v = 0.999 * v + 0.001 * grad_W * grad_W
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x504F4C59  # "POLY"
    out = struct.pack("<IIII", magic, d, C, F)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x504F4C59) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + (long)d * 2 * 4 + (long)F * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sigma = mu + d;
    const float *W = sigma + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *z = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            float s = sigma[j];
            z[j] = (xi[j] - mu[j]) / (s != 0.0f ? s : 1.0f);
        }

        for (int c = 0; c < C; c++) scores[c] = W[c];  // bias at feature 0

        // linear terms: features 1..d
        for (int j = 0; j < d; j++) {
            const float *w = W + (1 + j) * C;
            float zj = z[j];
            for (int c = 0; c < C; c++) scores[c] += zj * w[c];
        }

        // pairwise terms: features 1+d .. F-1
        int fidx = 1 + d;
        for (int i = 0; i < d; i++) {
            for (int j = i; j < d; j++) {
                const float *w = W + fidx * C;
                float prod = z[i] * z[j];
                for (int c = 0; c < C; c++) scores[c] += prod * w[c];
                fidx++;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```