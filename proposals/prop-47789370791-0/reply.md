```hypothesis
Family: label-rbf (RBF network with k-means centers + ridge regression).
Why: 8x8 digit patterns benefit from localized radial basis functions; k-means centers capture prototypical strokes, ridge regression gives smooth nonlinear boundaries. Fast inference: O(K*d) distance + exp + linear (K=32, d=64 ≈ 5k FLOPs).
Failure: dev accuracy ≤ 0.965 or inference > 20k Ir/item (linear is 5k Ir/item @ 0.961).
```

```python
"""RBF network with k-means centers and ridge regression output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Encodes pixels as z-scores.
Tunes K, gamma, lambda on last 20% of train, then trains on all."""
import json, os, struct, sys

import numpy as np

# Single-threaded BLAS
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

SEED = 1
TUNING_FRAC = 0.2
K_CHOICES = [16, 32, 48]
GAMMA_CHOICES = [0.02, 0.05, 0.1, 0.2]
LAMBDA_CHOICES = [1e-4, 1e-3, 1e-2]
KMEANS_ITERS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, K, rng, max_iter=50):
    n, d = X.shape
    centers = np.empty((K, d), dtype=np.float32)
    # k-means++ init
    idx = rng.integers(n)
    centers[0] = X[idx]
    for i in range(1, K):
        diff = X[:, None] - centers[:i][None]
        dist2 = np.sum(diff**2, axis=2)
        min_dist2 = np.min(dist2, axis=1)
        if min_dist2.sum() == 0:
            idx = rng.integers(n)
        else:
            probs = min_dist2 / min_dist2.sum()
            idx = rng.choice(n, p=probs)
        centers[i] = X[idx]
    # Lloyd
    for _ in range(max_iter):
        diff = X[:, None] - centers[None]
        dist2 = np.sum(diff**2, axis=2)
        labels = np.argmin(dist2, axis=1)
        new_centers = np.zeros_like(centers)
        for k in range(K):
            mask = (labels == k)
            if np.any(mask):
                new_centers[k] = X[mask].mean(axis=0)
            else:
                idx = rng.integers(n)
                new_centers[k] = X[idx]
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    return centers

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Split tuning (last 20% in file order)
    n_tune = max(1, int(n * TUNING_FRAC))
    idx_train = np.arange(n - n_tune)
    idx_tune = np.arange(n - n_tune, n)

    X_train_raw = X_bytes[idx_train].astype(np.float64)
    X_tune_raw = X_bytes[idx_tune].astype(np.float64)
    y_train = y[idx_train]
    y_tune = y[idx_tune]

    # Z-score encoding using training portion
    mean = X_train_raw.mean(axis=0)
    std = X_train_raw.std(axis=0)
    std[std == 0] = 1.0
    X_train = (X_train_raw - mean) / std
    X_tune = (X_tune_raw - mean) / std

    # One-hot labels
    Y_train = np.zeros((len(y_train), C), dtype=np.float32)
    Y_train[np.arange(len(y_train)), y_train] = 1.0
    Y_tune = np.zeros((len(y_tune), C), dtype=np.float32)
    Y_tune[np.arange(len(y_tune)), y_tune] = 1.0

    best_acc = -1.0
    best_K = best_gamma = best_lam = None
    best_centers = None
    best_W = None

    for K in K_CHOICES:
        centers = kmeans(X_train.astype(np.float32), K, rng, KMEANS_ITERS)
        # Precompute squared distances
        diff_train = X_train[:, None] - centers[None]
        dist2_train = np.sum(diff_train**2, axis=2)
        diff_tune = X_tune[:, None] - centers[None]
        dist2_tune = np.sum(diff_tune**2, axis=2)

        for gamma in GAMMA_CHOICES:
            Phi_train = np.exp(-gamma * dist2_train)
            Phi_tune = np.exp(-gamma * dist2_tune)
            for lam in LAMBDA_CHOICES:
                A = Phi_train.T @ Phi_train + lam * np.eye(K, dtype=np.float32)
                B = Phi_train.T @ Y_train
                try:
                    W = np.linalg.solve(A, B)
                except np.linalg.LinAlgError:
                    continue
                scores = Phi_tune @ W
                preds = np.argmax(scores, axis=1)
                acc = (preds == y_tune).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_K, best_gamma, best_lam = K, gamma, lam
                    best_centers = centers.copy()
                    best_W = W.copy()

    # Retrain on all data with best hyperparameters
    X_all_raw = X_bytes.astype(np.float64)
    X_all = (X_all_raw - mean) / std
    y_all = y
    Y_all = np.zeros((n, C), dtype=np.float32)
    Y_all[np.arange(n), y_all] = 1.0

    centers = kmeans(X_all.astype(np.float32), best_K, rng, KMEANS_ITERS)
    diff_all = X_all[:, None] - centers[None]
    dist2_all = np.sum(diff_all**2, axis=2)
    Phi_all = np.exp(-best_gamma * dist2_all)
    A = Phi_all.T @ Phi_all + best_lam * np.eye(best_K, dtype=np.float32)
    B = Phi_all.T @ Y_all
    W = np.linalg.solve(A, B)

    # Write weights: magic, d, K, C; mean[d]; std[d]; centers[K][d]; gamma; W[K][C]
    out = struct.pack("<4i", 0x52424631, d, best_K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += centers.astype("<f4").tobytes()
    out += struct.pack("<f", best_gamma)
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* RBF network inference: ./infer weights.bin in.rec N */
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
    if (nw < 16 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    /* Layout: hdr(16) + mean[d] + std[d] + centers[K][d] + gamma + W[K][C] */
    long expected = 16 + 4L*d + 4L*d + 4L*K*d + 4 + 4L*K*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *centers = std + d;
    const float *gamma_ptr = (const float *)(centers + (long)K * d);
    const float gamma = *gamma_ptr;
    const float *W = gamma_ptr + 1;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* Encode: z = (xi - mean) / std */
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }
        /* Zero scores */
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        /* Accumulate RBF contributions */
        for (int k_idx = 0; k_idx < K; k_idx++) {
            const float *cptr = centers + (long)k_idx * d;
            float dist2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - cptr[j];
                dist2 += diff * diff;
            }
            float act = expf(-gamma * dist2);
            const float *wptr = W + (long)k_idx * C;
            for (int c = 0; c < C; c++) {
                scores[c] += act * wptr[c];
            }
        }
        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```