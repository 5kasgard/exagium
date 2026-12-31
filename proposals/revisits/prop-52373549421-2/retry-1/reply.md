```hypothesis
Family: label-rbfnet — an RBF network: k-means centers over standardized pixels, a Gaussian basis
phi_k = exp(-gamma * ||x - c_k||^2), and a closed-form ridge (regularized least squares) readout.
Why it should do well: optdigits is nearly linearly separable after a nonlinear basis (poly and krr
answers both landed 0.989-0.992), and an RBF ridge is the cheap cousin of krr: inference is K center
distances (K*d mults, ~64*128 = 8k flops, far under gbdt's 41k instructions) plus one KxC matvec.
Closed-form training is deterministic (seeded k-means, one LAPACK solve), fast, and byte-reproducible.
A small (K, gamma) grid is chosen on the card's tuning split (last 20% of train.in), then refit on all
of train. Failure mode: if dev accuracy stays below ~0.979 (gbdt) or above ~10k instructions/item
without beating it, the basis is too weak/too costly and the family does not earn its slot.
```

```python
"""label-rbfnet: RBF network (seeded k-means centers + Gaussian basis + ridge readout) for label
tasks with fixed-size byte items. Deterministic: fixed seeds, single thread, closed-form solve.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: magic "RBF1" (4 bytes), int32 d, K, C; float32 gamma, mu[d], isd[d], centers[K*d],
W[K*C], b[C]. Inference: x' = (x-mu)*isd; phi = exp(-gamma*||x'-c||^2); argmax(W^T phi + b)."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import struct
import sys

import numpy as np

LAM = 1e-3
SEED = 1
GRID_K = [64, 96, 128]
GRID_G = [1.0, 2.0, 4.0, 8.0]
KM_ITERS = 12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng):
    n = len(X)
    C = X[rng.permutation(n)[:K]].copy()
    for _ in range(KM_ITERS):
        d2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        lab = d2.argmin(1)
        for k in range(K):
            m = lab == k
            if m.any():
                C[k] = X[m].mean(0)
            else:
                C[k] = X[rng.integers(n)]
    return C


def phi_of(X, C, gamma):
    d2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    return np.exp(-gamma * d2)


def fit(X, y, C_n, K, gamma, rng):
    Cm = kmeans(X, K, rng)
    Phi = phi_of(X, Cm, gamma)
    n = len(X)
    Ph = np.concatenate([Phi, np.ones((n, 1))], axis=1)
    Y = np.zeros((n, C_n), dtype=np.float64)
    Y[np.arange(n), y] = 1.0
    A = Ph.T @ Ph
    A[:-1, :-1] += LAM * np.eye(K)
    Wfull = np.linalg.solve(A, Ph.T @ Y)
    return Cm, Wfull[:-1], Wfull[-1]


def predict(X, Cm, W, b, gamma):
    return (phi_of(X, Cm, gamma) @ W + b).argmax(1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64) / 16.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    rng = np.random.default_rng(SEED)

    mu = X.mean(0)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    isd = 1.0 / sd
    Xs = (X - mu) * isd

    n_tune = max(1, n // 5)
    cut = n - n_tune
    Xtr, ytr, Xtu, ytu = Xs[:cut], y[:cut], Xs[cut:], y[cut:]

    best, best_cfg, best_acc = -1.0, (GRID_K[0], GRID_G[0]), -1.0
    for K in GRID_K:
        for g in GRID_G:
            Cm, W, b = fit(Xtr, ytr, C, K, g, np.random.default_rng(SEED + 7))
            acc = float((predict(Xtu, Cm, W, b, g) == ytu).mean())
            if acc > best_acc:
                best_acc, best_cfg = acc, (K, g)
    K, g = best_cfg

    Cm, W, b = fit(Xs, y, C, K, g, np.random.default_rng(SEED + 7))
    out = struct.pack("<4siii", b"RBF1", d, K, C) + struct.pack("<f", g)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += Cm.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbfnet inference: ./infer weights.bin in.rec N
 * Weights (see train.py): "RBF1", int32 d,K,C; float32 gamma, mu[d], isd[d], centers[K*d], W[K*C], b[C].
 * Per item: x' = (x-mu)*isd; phi_k = exp(-gamma*||x'-c_k||^2); score_c = b_c + sum_k phi_k*W[k*C+c];
 * output one byte: argmax (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || memcmp(wb, "RBF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, K, C;
    memcpy(&d, wb + 4, 4); memcpy(&K, wb + 8, 4); memcpy(&C, wb + 12, 4);
    float gamma;
    memcpy(&gamma, wb + 16, 4);
    if (d < 1 || K < 1 || C < 1 || C > 256 ||
        nw != 20L + 4L * (2L * d + (long)K * d + (long)K * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 20), *isd = mu + d;
    const float *ctr = isd + d, *W = ctr + (long)K * d, *b = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * K);
    float *xs = malloc(sizeof(float) * d);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xs[j] = ((float)xi[j] - mu[j]) * isd[j];
        for (int u = 0; u < K; u++) {
            const float *c = ctr + (long)u * d;
            float d2 = 0.0f;
            for (int j = 0; j < d; j++) { float e = xs[j] - c[j]; d2 += e * e; }
            phi[u] = expf(-gamma * d2);
        }
        for (int cl = 0; cl < C; cl++) s[cl] = b[cl];
        for (int u = 0; u < K; u++) {
            float p = phi[u];
            const float *wu = W + (long)u * C;
            for (int cl = 0; cl < C; cl++) s[cl] += p * wu[cl];
        }
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (s[cl] > s[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```