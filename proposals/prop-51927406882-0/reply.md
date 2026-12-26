```hypothesis
Family: label-rbf — landmark (Nystrom) RBF kernel-ridge classifier. Landmark prototypes are sampled
from the training bytes with a fixed seed; alpha = (K_PP + lambda*I)^-1 Y solves one multi-class ridge
system in closed form (deterministic, no SGD), with gamma/lambda chosen on the card's tuning split
(last 20% of train.in), then refit on all of train.
Why it should do well: optdigits is a small, well-separated 10-class problem where an RBF-kernel
machine is near the Bayes rate (RBF-SVM is a classic ~0.98 method on UCI optdigits), and kernel ridge
with 256 landmarks matches it while training in seconds. Inference is ~64 int ops + one exp per
landmark plus a 256x10 dot, roughly 25k instructions/item — cheaper than label-gbdt's 41.7k, so the
goal is to beat 0.9791 dev accuracy at lower cost.
What would show it does not: if tuning-split-selected gamma/lambda still leave dev accuracy below
label-gbdt (0.9791), the 256-landmark Nystrom approximation underfits this task and the family should
be dropped or given a much larger landmark budget.
```

```python
"""Landmark RBF kernel-ridge classifier (label-rbf) for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seeds 1/2, single thread)
Hyperparameters gamma, lambda are chosen on the tuning split (last 20% of train.in in file order),
then the model is refit on all of train with fresh landmarks. Weights: int32 magic 0x4B524231,
d, L, C; float32 gamma; float32 W[L][C]; uint8 protos[L][d]. Prediction: argmax_c k(x,P) W + b, b=0."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, struct, sys

import numpy as np

MAGIC = 0x4B524231
SEED = 1
L = 256
GAMMAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
LAMS = [0.01, 0.03, 0.1, 0.3, 1.0]


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def d2(A, B):
    """Squared euclidean distances, A: m x d, B: l x d (float64)."""
    aa = (A.astype(np.float64) ** 2).sum(1)[:, None]
    bb = (B.astype(np.float64) ** 2).sum(1)[None, :]
    ab = A.astype(np.float64) @ B.T.astype(np.float64)
    return np.maximum(aa + bb - 2.0 * ab, 0.0)


def fit_alpha(X, y, idx, gamma, lam, C):
    P = X[idx]
    K = np.exp(-gamma * d2(P, P))
    Y = np.zeros((len(idx), C))
    Y[np.arange(len(idx)), y[idx]] = 1.0
    A = np.linalg.solve(K + lam * np.eye(len(idx)), Y)
    return P, A


def predict(X, P, A, gamma):
    Kx = np.exp(-gamma * d2(X, P))
    return np.argmax(Kx @ A, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    ntr = int(n * 0.8)  # tuning = last 20% in file order
    Xa, ya, Xt, yt = X[:ntr], y[:ntr], X[ntr:], y[ntr:]

    rng = np.random.default_rng(SEED)
    lm = min(L, ntr)
    idx_t = rng.choice(ntr, lm, replace=False)
    best_acc, best_g, best_l = -1.0, GAMMAS[0], LAMS[0]
    for g in GAMMAS:
        P, A = fit_alpha(Xa, ya, idx_t, g, best_l, C)
        for lam in LAMS:
            P, A = fit_alpha(Xa, ya, idx_t, g, lam, C)
            acc = float((predict(Xt, P, A, g) == yt).mean())
            if acc > best_acc:
                best_acc, best_g, best_l = acc, g, lam

    rng2 = np.random.default_rng(SEED + 1)
    lm = min(L, n)
    idx = rng2.choice(n, lm, replace=False)
    P, A = fit_alpha(X, y, idx, best_g, best_l, C)

    out = struct.pack("<4i", MAGIC, d, len(idx), C)
    out += np.float32(best_g).astype("<f4").tobytes()
    out += A.astype("<f4").tobytes()
    out += P.astype(np.uint8).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Landmark RBF kernel-ridge (label-rbf): ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x4B524231, d, L, C; float32 gamma; float32 W[L][C]; uint8 protos[L][d]. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 20 || memcmp(wb, "1BRK", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, Lm, C;
    memcpy(&d, wb + 4, 4); memcpy(&Lm, wb + 8, 4); memcpy(&C, wb + 12, 4);
    float gamma;
    memcpy(&gamma, wb + 16, 4);
    if (d < 1 || Lm < 1 || C < 1 || C > 256 ||
        nw != 20 + 4L * Lm * C + (long)Lm * d) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(wb + 20);
    const unsigned char *P = wb + 20 + 4L * Lm * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *ker = malloc(sizeof(float) * Lm);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int l = 0; l < Lm; l++) {
            const unsigned char *p = P + (long)l * d;
            int dist = 0;
            for (int j = 0; j < d; j++) { int t = (int)xi[j] - (int)p[j]; dist += t * t; }
            ker[l] = expf(-gamma * (float)dist);
        }
        for (int c = 0; c < C; c++) s[c] = 0.0f;
        for (int l = 0; l < Lm; l++) {
            float w = ker[l];
            const float *wl = W + (long)l * C;
            for (int c = 0; c < C; c++) s[c] += w * wl[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```