```hypothesis
Family: label-nystrom-rbf — kernel ridge classification with an RBF kernel, made cheap by a
Nyström approximation: M deterministic (seeded k-means) landmarks approximate the kernel,
and the dual solve collapses to an M×C float weight matrix. optdigits is small, low-dimensional
(64 ordinal counts), and known to be nearly linearly separable after a smooth RBF map; ridge
on kernel features typically matches or beats GBDT here at a fraction of inference cost
(~M*(64+10) flops/item ≈ 19k for M=256, vs 42k for label-gbdt). (σ, λ, M) are chosen on the
card's tuning split (last 20% of train.in in file order), then the model is refit on all of train.
Failure mode: if dev accuracy stays below label-gbdt's 0.9791 across the whole grid, the RBF
ridge/Nyström approximation is too weak on this data and the family should be dropped.
```
```python
"""label-nystrom-rbf: RBF kernel ridge classifier with a Nyström landmark approximation.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Hyperparameters (M landmarks, RBF sigma, ridge lambda) are chosen on the tuning split
(last 20% of train.in in file order), then the model is refit on all of train.
Weights: int32 magic 0x52424631, d, M, C; float32 sigma2, L[M][d] (scaled landmarks),
W[M][C] (ridge dual weights)."""
import json, struct, sys

import numpy as np

SEED = 1
MS = [64, 128, 256]
SIGMAS = [2.0, 4.0, 8.0]
LAMBDAS = [1e-2, 1e-1, 1.0]
KM_ITERS = 15
MAGIC = 0x52424631  # "RBF1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def d2_matrix(A, B):
    """Squared euclidean distances, A[n,d] vs B[m,d] -> n x m."""
    aa = (A * A).sum(1)[:, None]
    bb = (B * B).sum(1)[None, :]
    D = aa + bb - 2.0 * (A @ B.T)
    return np.maximum(D, 0.0)


def kmeans_landmarks(X, M, rng):
    idx = rng.permutation(len(X))[:M]
    L = X[idx].copy()
    for _ in range(KM_ITERS):
        assign = d2_matrix(X, L).argmin(1)
        newL = L.copy()
        for m in range(M):
            mask = assign == m
            if mask.any():
                newL[m] = X[mask].mean(0)
        L = newL
    return L


def fit_eval(Xtr, ytr, Xte, yte, C, M, sigma, lam, rng):
    L = kmeans_landmarks(Xtr, M, rng)
    s2 = sigma * sigma
    Phi_tr = np.exp(-d2_matrix(Xtr, L) / (2.0 * s2))
    Y = np.zeros((len(ytr), C), np.float64)
    Y[np.arange(len(ytr)), ytr] = 1.0
    G = Phi_tr.T @ Phi_tr + lam * M * np.eye(M)
    W = np.linalg.solve(G, Phi_tr.T @ Y)
    Phi_te = np.exp(-d2_matrix(Xte, L) / (2.0 * s2))
    pred = (Phi_te @ W).argmax(1)
    return float((pred == yte).mean()), L, W, s2


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64) / 16.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    n_tune = n - n * 4 // 5  # last 20% in file order
    Xfit, yfit = X[: n - n_tune], y[: n - n_tune]
    Xtun, ytun = X[n - n_tune:], y[n - n_tune:]

    best = (-1.0, None)
    for M in MS:
        for sigma in SIGMAS:
            for lam in LAMBDAS:
                rng = np.random.default_rng(SEED)
                acc, _, _, _ = fit_eval(Xfit, yfit, Xtun, ytun, C, M, sigma, lam, rng)
                cand = (acc, M, sigma, lam)
                if best[0] is None or acc > best[0] or (acc == best[0] and cand[1:] < best[1][1:]):
                    best = (acc, (M, sigma, lam))
    M, sigma, lam = best[1]

    rng = np.random.default_rng(SEED)
    _, L, W, s2 = fit_eval(X, y, X[:1], y[:1], C, M, sigma, lam, rng)  # refit on all of train

    out = struct.pack("<4i", MAGIC, d, M, C)
    out += np.array([s2], "<f4").tobytes()
    out += L.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-nystrom-rbf inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x52424631, d, M, C; float32 sigma2, L[M][d], W[M][C].
 * Per item: phi[m] = exp(-||x-L[m]||^2 / (2*sigma2)); score[c] = sum_m phi[m]*W[m][c];
 * output argmax class (first max wins), one byte. */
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
    int32_t d, M, C;
    memcpy(&d, wb + 4, 4); memcpy(&M, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (d < 1 || d > 65536 || M < 1 || M > 100000 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 16 + 4L + 4L * M * d + 4L * M * C) { fprintf(stderr, "bad weights size\n"); return 3; }
    float sigma2; memcpy(&sigma2, wb + 16, 4);
    if (!(sigma2 > 0.0f)) { fprintf(stderr, "bad sigma\n"); return 3; }
    const float *L = (const float *)(wb + 20);
    const float *W = L + (long)M * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * M);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int m = 0; m < M; m++) {
            const float *lm = L + (long)m * d;
            float dd = 0.0f;
            for (int j = 0; j < d; j++) {
                float t = xi[j] / 16.0f - lm[j];
                dd += t * t;
            }
            phi[m] = expf(-dd / (2.0f * sigma2));
        }
        for (int c = 0; c < C; c++) sc[c] = 0.0f;
        for (int m = 0; m < M; m++) {
            float p = phi[m];
            if (p > 0.0f) {
                const float *wm = W + (long)m * C;
                for (int c = 0; c < C; c++) sc[c] += p * wm[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```