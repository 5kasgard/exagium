```hypothesis
Family: label-rbf (RBF network with per-class k-means centers).
Why: Optdigits pixels have spatial structure; RBF centers capture local nonlinearities better than a global linear model, while fixed centers (5/class = 50 total) keep inference ~6x label-linear cost, far below k-NN.
Failure: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```
```python
"""label-rbf: RBF network with per-class k-means centers.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Hyperparameters chosen on last 20% of train.in (file order), then retrained on all data.
Weights format: magic 0x52424631, d, M, C; float32 mu[d], sd[d], centers[M*d], gamma, W[M*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
N_CENTERS_PER_CLASS_GRID = [3, 4, 5]
GAMMA_GRID = [0.1, 0.5, 1.0]
RIDGE_GRID = [1e-4, 1e-3, 1e-2]
KMEANS_MAX_ITER = 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, k, rng, max_iter=50):
    """X: (n, d), returns centers (k, d). Deterministic init: first k points."""
    n, d = X.shape
    if n <= k:
        centers = np.zeros((k, d), dtype=np.float32)
        centers[:n] = X
        if n < k:
            centers[n:] = X[0]
        return centers
    centers = X[:k].copy().astype(np.float32)
    for _ in range(max_iter):
        diff = X[:, None, :] - centers[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_centers = np.zeros((k, d), dtype=np.float32)
        counts = np.zeros(k, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_centers[c] += X[i]
            counts[c] += 1
        for j in range(k):
            if counts[j] > 0:
                new_centers[j] /= counts[j]
            else:
                new_centers[j] = centers[j]
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    return centers


def build_rbf(X, centers, gamma):
    """X: (n, d), centers: (M, d) -> Phi: (n, M)"""
    diff = X[:, None, :] - centers[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    return np.exp(-gamma * dist2).astype(np.float32)


def ridge_fit(Phi, Y, lam):
    """Phi: (n, M), Y: (n, C) -> W: (M, C), b: (C,)  (no bias reg)"""
    n, M = Phi.shape
    C = Y.shape[1]
    A = Phi.T @ Phi + lam * np.eye(M, dtype=np.float32)
    B = Phi.T @ Y
    W = np.linalg.solve(A, B)
    b = (Y - Phi @ W).mean(axis=0)
    return W, b


def accuracy_score(y_true, y_pred):
    return (y_true == y_pred).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    # Standardize per feature on full train (will recompute after tuning)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # Split: last 20% for tuning (file order)
    split = int(0.8 * n)
    Z_tr, Z_tune = Z[:split], Z[split:]
    y_tr, y_tune = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_params = None
    best_centers = None

    # Grid search
    for n_centers_pc in N_CENTERS_PER_CLASS_GRID:
        M = n_centers_pc * C
        # Build centers per class on training split
        centers_list = []
        for c in range(C):
            Xc = Z_tr[y_tr == c]
            if len(Xc) == 0:
                centers_list.append(np.zeros((n_centers_pc, d), dtype=np.float32))
            else:
                centers_list.append(kmeans(Xc, n_centers_pc, rng, KMEANS_MAX_ITER))
        centers = np.vstack(centers_list)

        for gamma in GAMMA_GRID:
            Phi_tr = build_rbf(Z_tr, centers, gamma)
            Phi_tune = build_rbf(Z_tune, centers, gamma)
            Y_tr = np.zeros((len(y_tr), C), dtype=np.float32)
            Y_tr[np.arange(len(y_tr)), y_tr] = 1.0

            for lam in RIDGE_GRID:
                W, b = ridge_fit(Phi_tr, Y_tr, lam)
                scores_tune = Phi_tune @ W + b
                pred_tune = scores_tune.argmax(axis=1)
                acc = accuracy_score(y_tune, pred_tune)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (n_centers_pc, gamma, lam)
                    best_centers = centers.copy()

    print(f"Tuned: n_centers_pc={best_params[0]}, gamma={best_params[1]}, ridge={best_params[2]}, tune_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best params
    n_centers_pc, gamma, lam = best_params
    M = n_centers_pc * C
    centers_list = []
    for c in range(C):
        Xc = Z[y == c]
        if len(Xc) == 0:
            centers_list.append(np.zeros((n_centers_pc, d), dtype=np.float32))
        else:
            centers_list.append(kmeans(Xc, n_centers_pc, rng, KMEANS_MAX_ITER))
    centers = np.vstack(centers_list)

    Phi_all = build_rbf(Z, centers, gamma)
    Y_all = np.zeros((n, C), dtype=np.float32)
    Y_all[np.arange(n), y] = 1.0
    W, b = ridge_fit(Phi_all, Y_all, lam)

    # Save weights
    magic = 0x52424631  # "RBF1"
    out = struct.pack("<4i", magic, d, M, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += centers.astype("<f4").tobytes()
    out += struct.pack("<f", gamma)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: 1 byte class.
 * Weights format: int32 magic(0x52424631), d, M, C; float32 mu[d], sd[d], centers[M*d], gamma, W[M*C], b[C]. */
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
    int d = hd[1], M = hd[2], C = hd[3];
    if (d <= 0 || M <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float *mu = ptr; ptr += d;
    float *sd = ptr; ptr += d;
    float *centers = ptr; ptr += (long)M * d;
    float gamma = *ptr++; 
    float *W = ptr; ptr += (long)M * C;
    float *b = ptr;

    long expected = 16 + 4L * (2L * d + (long)M * d + 1 + (long)M * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * M);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];

        for (int m = 0; m < M; m++) {
            float dist2 = 0.0f;
            const float *c = centers + (long)m * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - c[j];
                dist2 += diff * diff;
            }
            phi[m] = expf(-gamma * dist2);
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int m = 0; m < M; m++) {
            float pm = phi[m];
            const float *wm = W + (long)m * C;
            for (int c = 0; c < C; c++) scores[c] += pm * wm[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```