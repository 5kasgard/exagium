```hypothesis
Family: label-diff (linear on temporal differences). Anomalies (spike, level shift, frequency change) create sharp signatures in first and second differences of the sinusoidal signal. A linear classifier on z-scored original (64), first-diff (63), and second-diff (62) features (189 total) captures these patterns better than per-position z-scoring alone, while inference remains O(d) with tiny constant. If dev accuracy does not exceed label-linear by >1%, the feature set is insufficient for this anomaly type.
```

```python
"""label-diff: linear classifier on original, first-diff, second-diff features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3]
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

def extract_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    f0 = X.astype(np.float32)                       # 64
    f1 = X[:, 1:] - X[:, :-1]                       # 63
    f2 = X[:, 2:] - 2*X[:, 1:-1] + X[:, :-2]        # 62
    return np.concatenate([f0, f1, f2], axis=1)     # (n, 189)

def zscore_fit(F):
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)

def zscore_apply(F, mu, sd):
    return (F - mu) / sd

def train_logreg(Z, y, C, lr, l2, epochs, rng):
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gradW = z.T @ g + l2 * W
            gradb = g.sum(0)
            t += 1
            mW = 0.9 * mW + 0.1 * gradW
            vW = 0.999 * vW + 0.001 * gradW * gradW
            mb = 0.9 * mb + 0.1 * gradb
            vb = 0.999 * vb + 0.001 * gradb * gradb
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b

def accuracy(Z, y, W, b):
    S = Z @ W + b
    pred = S.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X)
    split = int(0.8 * n)  # last 20% for tuning
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]

    F_tr = extract_features(X_tr)
    F_tune = extract_features(X_tune)
    mu, sd = zscore_fit(F_tr)
    Z_tr = zscore_apply(F_tr, mu, sd)
    Z_tune = zscore_apply(F_tune, mu, sd)

    rng = np.random.default_rng(SEED)
    best_acc, best_W, best_b, best_lr, best_l2 = -1, None, None, None, None
    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_logreg(Z_tr, y_tr, C, lr, l2, MAX_EPOCHS, np.random.default_rng(SEED))
            acc = accuracy(Z_tune, y_tune, W, b)
            if acc > best_acc:
                best_acc, best_W, best_b, best_lr, best_l2 = acc, W, b, lr, l2

    # Retrain on all data with best hyperparameters
    F_all = extract_features(X)
    mu_all, sd_all = zscore_fit(F_all)
    Z_all = zscore_apply(F_all, mu_all, sd_all)
    W_final, b_final = train_logreg(Z_all, y, C, best_lr, best_l2, MAX_EPOCHS, np.random.default_rng(SEED))

    # Export weights.bin: magic, d, n_feat, C; float32 mu[n_feat], sd[n_feat], W[n_feat*C], b[C]
    n_feat = 189
    magic = 0x44494644  # "DIFD"
    hdr = struct.pack("<4i", magic, X.shape[1], n_feat, C)
    body = mu_all.astype("<f4").tobytes() + sd_all.astype("<f4").tobytes()
    body += W_final.astype("<f4").tobytes() + b_final.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```

```c
/* label-diff infer: ./infer weights.bin in.rec N
 * Features: original (64), first-diff (63), second-diff (62) = 189.
 * Weights file: magic 0x44494644, d, n_feat, C; float32 mu[n_feat], sd[n_feat], W[n_feat*C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x44494644) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_feat = hd[2], C = hd[3];
    if (d != 64 || n_feat != 189 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * (2 * n_feat + n_feat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + n_feat;
    const float *W  = sd + n_feat;
    const float *b  = W + n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // original
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // first diff
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)xi[j+1] - (float)xi[j];
        // second diff
        for (int j = 0; j < 62; j++) feat[127 + j] = (float)xi[j+2] - 2.0f*(float)xi[j+1] + (float)xi[j];

        // normalize and compute scores
        score[0] = b[0]; score[1] = b[1];
        for (int f = 0; f < n_feat; f++) {
            float val = (feat[f] - mu[f]) / sd[f];
            score[0] += val * W[f * C + 0];
            score[1] += val * W[f * C + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```