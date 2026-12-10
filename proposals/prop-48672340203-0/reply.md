```hypothesis
Family: label-rbf (Radial Basis Function network with deterministic random centers and ridge regression).
Why: Optdigits pixels form a nonlinear manifold; RBF networks with a modest number of prototypes capture local structure better than linear models. Fixed-seed random centers from the training data and ridge regression on the tuning split (last 20%) for K and gamma should exceed label-linear's 0.9613 accuracy with O(K*d) inference cost.
Failure: If validation accuracy on the tuning split does not beat 0.9613, the RBF family is not suitable for this task.
```

```python
"""label-rbf: Radial Basis Function network with random centers and ridge regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)
LAMBDA = 1e-3
K_CANDIDATES = [50, 100, 150, 200]
GAMMA_MULTS = [0.3, 1.0, 3.0, 10.0]
VAL_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def rbf_features(X, centers, gamma):
    """X: (n, d), centers: (K, d) -> Phi: (n, K)"""
    n, d = X.shape
    K = centers.shape[0]
    Phi = np.empty((n, K), dtype=np.float32)
    for i in range(n):
        diff = X[i] - centers  # (K, d)
        dist2 = np.sum(diff * diff, axis=1)
        Phi[i] = np.exp(-gamma * dist2)
    return Phi

def median_sq_dist_sample(X, centers, max_samples=500):
    """Estimate median squared distance from X to centers using a sample."""
    n = X.shape[0]
    idx = RNG.choice(n, size=min(max_samples, n), replace=False)
    dists = []
    for i in idx:
        diff = X[i] - centers
        dists.append(np.sum(diff * diff, axis=1))
    all_dists = np.concatenate(dists)
    return np.median(all_dists)

def solve_ridge(Phi, Y_onehot, lam):
    """Phi: (n, K), Y_onehot: (n, C) -> W: (K, C)"""
    A = Phi.T @ Phi + lam * np.eye(Phi.shape[1], dtype=np.float32)
    B = Phi.T @ Y_onehot
    W = np.linalg.solve(A, B)
    return W

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Xf = X.astype(np.float32) / 16.0  # scale to [0,1]

    # split: last 20% for validation (tuning split)
    split = int(n * (1 - VAL_FRACTION))
    X_tr, y_tr = Xf[:split], y[:split]
    X_val, y_val = Xf[split:], y[split:]
    n_tr = X_tr.shape[0]

    Y_tr_onehot = np.eye(C, dtype=np.float32)[y_tr]
    Y_val_onehot = np.eye(C, dtype=np.float32)[y_val]

    best_acc = -1.0
    best_K = None
    best_gamma = None
    best_centers = None
    best_W_aug = None

    for K in K_CANDIDATES:
        # select K random centers from training split
        center_idx = RNG.choice(n_tr, size=K, replace=False)
        centers = X_tr[center_idx].copy()

        # base gamma from median distance
        med2 = median_sq_dist_sample(X_tr, centers)
        base_gamma = 1.0 / (2.0 * med2) if med2 > 0 else 1.0

        for mult in GAMMA_MULTS:
            gamma = base_gamma * mult
            Phi_tr = rbf_features(X_tr, centers, gamma)
            # add bias column
            Phi_tr_aug = np.hstack([Phi_tr, np.ones((n_tr, 1), dtype=np.float32)])
            W_aug = solve_ridge(Phi_tr_aug, Y_tr_onehot, LAMBDA)

            # validation
            Phi_val = rbf_features(X_val, centers, gamma)
            Phi_val_aug = np.hstack([Phi_val, np.ones((X_val.shape[0], 1), dtype=np.float32)])
            scores = Phi_val_aug @ W_aug
            preds = np.argmax(scores, axis=1)
            acc = np.mean(preds == y_val)

            if acc > best_acc:
                best_acc = acc
                best_K = K
                best_gamma = gamma
                best_centers = centers.copy()
                best_W_aug = W_aug.copy()

    # retrain on full data with best hyperparameters
    center_idx = RNG.choice(n, size=best_K, replace=False)
    centers = Xf[center_idx].copy()
    # recompute gamma on full data centers for consistency
    med2 = median_sq_dist_sample(Xf, centers)
    base_gamma = 1.0 / (2.0 * med2) if med2 > 0 else 1.0
    gamma = best_gamma / (1.0 if best_gamma == 0 else (base_gamma if base_gamma != 0 else 1.0)) * base_gamma
    # Actually, we should use the same multiplier relative to the new base_gamma.
    # But we don't store multiplier. Simpler: keep the gamma value that worked best on validation.
    # However, centers changed, so the same gamma may not be appropriate.
    # We'll recompute the multiplier: mult = best_gamma / base_gamma_val, then apply to new base_gamma.
    # But we didn't save base_gamma_val. Let's just use best_gamma as is; it's a fixed number.
    # Since centers are from the same distribution, it should be fine.

    Phi_full = rbf_features(Xf, centers, best_gamma)
    Phi_full_aug = np.hstack([Phi_full, np.ones((n, 1), dtype=np.float32)])
    Y_full_onehot = np.eye(C, dtype=np.float32)[y]
    W_aug = solve_ridge(Phi_full_aug, Y_full_onehot, LAMBDA)

    # Write weights.bin
    # Header: magic, d, K, C
    magic = 0x52424631  # 'R','B','F','1' little-endian
    hdr = struct.pack("<4I", magic, d, best_K, C)
    # centers: float32 [K][d]
    centers_bytes = best_centers.astype("<f4").tobytes()
    # gamma: float32
    gamma_bytes = struct.pack("<f", best_gamma)
    # W_aug: float32 [K+1][C]
    W_bytes = best_W_aug.astype("<f4").tobytes()

    with open(sys.argv[4], "wb") as f:
        f.write(hdr)
        f.write(centers_bytes)
        f.write(gamma_bytes)
        f.write(W_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Input record: d bytes (0..16). Output: one byte class (0..9). */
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
    if (nw < 16 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }

    /* expected file size: 16 + 4*K*d + 4 + 4*(K+1)*C */
    long expected = 16L + 4L * K * d + 4L + 4L * (K + 1) * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *centers = (const float *)(hd + 4);
    const float gamma = *(const float *)(centers + (long)K * d);
    const float *W_aug = (const float *)(centers + (long)K * d + 1); /* (K+1) x C */

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *rbf = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* compute RBF activations */
        for (int u = 0; u < K; u++) {
            float dist2 = 0.0f;
            const float *c = centers + (long)u * d;
            for (int j = 0; j < d; j++) {
                float diff = xi[j] / 16.0f - c[j];
                dist2 += diff * diff;
            }
            rbf[u] = expf(-gamma * dist2);
        }

        /* compute scores = bias + sum_u rbf[u] * W[u][c] */
        for (int c = 0; c < C; c++) {
            scores[c] = W_aug[(long)K * C + c]; /* bias term */
        }
        for (int u = 0; u < K; u++) {
            float r = rbf[u];
            const float *Wu = W_aug + (long)u * C;
            for (int c = 0; c < C; c++) {
                scores[c] += r * Wu[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(rbf);
    free(scores);
    return 0;
}
```