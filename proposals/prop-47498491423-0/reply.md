```hypothesis
Family: label-rbf — RBF network with k-means centers (K=50) and ridge-regression output layer.
Why: Optdigits pixels have local spatial structure; RBFs model non-linear boundaries better than linear
while staying faster than MLPs (no hidden-layer matmul). Fixed k-means++ init + closed-form ridge
ensures determinism and speed.
Failure signal: dev accuracy ≤ 0.965 (does not meaningfully beat label-linear's 0.961).
```
```python
"""label-rbf: RBF network (k-means centers + ridge output) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed=1)"""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 50                 # number of RBF centers
GAMMA = 0.1            # RBF width (will be tuned)
L2 = 1.0               # ridge penalty (will be tuned)
KM_ITERS = 20          # k-means iterations
TUNE_FRAC = 0.2        # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def zscore_fit(X):
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)

def zscore_apply(X, mu, sd):
    return ((X - mu) / sd).astype(np.float32)

def kmeans_pp(X, K, rng):
    n, d = X.shape
    cents = np.empty((K, d), np.float32)
    idx = rng.integers(n)
    cents[0] = X[idx]
    for k in range(1, K):
        dist2 = np.min(np.sum((X[:, None] - cents[:k])**2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        cents[k] = X[idx]
    return cents

def kmeans(X, cents, iters):
    for _ in range(iters):
        dist2 = np.sum((X[:, None] - cents)**2, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(len(cents), np.int32)
        for i, c in enumerate(assign):
            new_cents[c] += X[i]
            counts[c] += 1
        for k in range(len(cents)):
            if counts[k] > 0:
                cents[k] = new_cents[k] / counts[k]
    return cents

def rbf_features(X, cents, gamma):
    # X: (n, d), cents: (K, d) -> Phi: (n, K)
    dist2 = np.sum((X[:, None] - cents)**2, axis=2)
    return np.exp(-gamma * dist2).astype(np.float32)

def ridge_fit(Phi, Y, l2):
    # Phi: (n, K), Y: (n, C) one-hot -> W: (K, C), b: (C,)
    n, K = Phi.shape
    C = Y.shape[1]
    A = Phi.T @ Phi + l2 * np.eye(K, dtype=np.float32)
    W = np.linalg.solve(A, Phi.T @ Y).astype(np.float32)
    b = (Y - Phi @ W).mean(axis=0).astype(np.float32)
    return W, b

def accuracy(X, y, cents, gamma, W, b):
    Phi = rbf_features(X, cents, gamma)
    pred = np.argmax(Phi @ W + b, axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    rng = np.random.default_rng(SEED)

    # z-score
    mu, sd = zscore_fit(X)
    Xz = zscore_apply(X, mu, sd)

    # split for tuning
    n_tune = int(n * TUNE_FRAC)
    n_train = n - n_tune
    Xtr, Xte = Xz[:n_train], Xz[n_train:]
    ytr, yte = y[:n_train], y[n_train:]
    Ytr = np.eye(C, dtype=np.float32)[ytr]
    Yte = np.eye(C, dtype=np.float32)[yte]

    # hyperparameter grid search on tuning split
    best_acc, best_gamma, best_l2 = -1, GAMMA, L2
    for gamma in (0.05, 0.1, 0.2):
        cents = kmeans_pp(Xtr, K, rng)
        cents = kmeans(Xtr, cents, KM_ITERS)
        Phi_tr = rbf_features(Xtr, cents, gamma)
        Phi_te = rbf_features(Xte, cents, gamma)
        for l2 in (0.1, 1.0, 10.0):
            W, b = ridge_fit(Phi_tr, Ytr, l2)
            acc = accuracy(Xte, yte, cents, gamma, W, b)
            if acc > best_acc:
                best_acc, best_gamma, best_l2 = acc, gamma, l2
                best_cents = cents.copy()
                best_W, best_b = W.copy(), b.copy()

    # retrain on full data with best hyperparams
    cents = kmeans_pp(Xz, K, rng)
    cents = kmeans(Xz, cents, KM_ITERS)
    Phi = rbf_features(Xz, cents, best_gamma)
    Y = np.eye(C, dtype=np.float32)[y]
    W, b = ridge_fit(Phi, Y, best_l2)

    # pack weights: magic, d, K, C, mu[d], sd[d], cents[K][d], gamma, W[K][C], b[C]
    magic = 0x52424631  # 'RBF1'
    out = struct.pack("<4i", magic, d, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += best_cents.astype("<f4").tobytes()
    out += struct.pack("<f", best_gamma)
    out += best_W.astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0..9). */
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
    if (hd[0] != 0x52424631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 16
        + (size_t)d * 4 * 2          // mu, sd
        + (size_t)K * d * 4          // centers
        + 4                          // gamma
        + (size_t)K * C * 4          // W
        + (size_t)C * 4;             // b
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mu = (float *)(hd + 4);
    float *sd = mu + d;
    float *cents = sd + d;
    float gamma = *(float *)(cents + (size_t)K * d);
    float *W = (float *)((unsigned char *)(cents + (size_t)K * d) + 4);
    float *b = W + (size_t)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * K);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];

        // RBF features
        for (int c = 0; c < K; c++) {
            float dist2 = 0.0f;
            const float *cent = cents + (size_t)c * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - cent[j];
                dist2 += diff * diff;
            }
            phi[c] = expf(-gamma * dist2);
        }

        // linear output
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int r = 0; r < K; r++) {
            float ph = phi[r];
            const float *w = W + (size_t)r * C;
            for (int c = 0; c < C; c++) score[c] += ph * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```