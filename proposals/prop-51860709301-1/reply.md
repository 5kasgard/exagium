```hypothesis
Family: label-rff-ridge — kernel ridge classification with Random Fourier Features (Rahimi & Recht 2007).
The Gaussian-kernel Gram matrix on z-scored optdigits pixels is near-perfectly separable (knn hits 0.9718, and
kernel methods typically land at or above mlp on this dataset), but exact kernel machines are O(n) per item.
RFF gives a fixed D=512 random cosine map, so training is a closed-form 513x513 ridge solve (fast, fully
deterministic given seed 1) and inference is 64*512 mults + 512 cosf — roughly 30-50k instructions/item,
comparable to or below label-gbdt. Gamma and lambda are tuned only on the card's tuning split (last 20% of
train.in), then refit on all of train. Failure mode to watch for: if dev accuracy stays below ~0.979 (gbdt)
or below 0.977 (mlp16) at similar cost, the random feature budget is too small for this kernel and the
family does not earn its slot.
```
```python
"""label-rff-ridge: one-vs-all kernel ridge classification via Random Fourier Features.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Inputs are z-scored per byte (ordinal). Features: z_k = sqrt(2/D) cos(sqrt(gamma) v_k . x + u_k), v ~ N(0,I),
u ~ U(0,2pi), plus a constant 1. Closed-form multi-class ridge: W = (Z^T Z + lam I)^-1 Z^T Y.
gamma, lam tuned on the last 20% of train.in (file order), then refit on all of train.
Weights: int32 magic 0x31504652 ("RFP1"), d, D, C; float32 mu[d], isd[d], V[D][d] (pre-scaled), u[D],
W[D][C], bc[C]. Output byte = argmax (first max wins)."""
import json, math, struct, sys

import numpy as np

D = 512
SEED = 1
GAMMAS = (0.03, 0.1, 0.3)
LAMS = (1e-3, 1e-2, 1e-1)
MAGIC = 0x31504652


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)

    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    isd = 1.0 / sd
    Xn = ((X - mu) * isd).astype(np.float64)

    rng = np.random.default_rng(SEED)
    V0 = rng.standard_normal((D, d))
    u = rng.uniform(0.0, 2.0 * math.pi, D)
    Y = np.zeros((n, C), dtype=np.float64)
    Y[np.arange(n), y] = 1.0

    def fit(gam, lam):
        V = V0 * math.sqrt(gam)
        Z = np.cos(Xn @ V.T + u)
        Z *= math.sqrt(2.0 / D)
        Z = np.hstack([Z, np.ones((n, 1))])
        A = Z.T @ Z
        A[np.arange(D + 1), np.arange(D + 1)] += lam
        W = np.linalg.solve(A, Z.T @ Y)
        return V, W[:-1], W[-1]

    def acc(gam, lam, sl):
        V, W, bc = fit(gam, lam)
        Z = np.cos(Xn[sl] @ V.T + u) * math.sqrt(2.0 / D)
        pred = np.argmax(Z @ W + bc, axis=1)
        return (pred == y[sl]).mean()

    n_tune = n // 5
    tune = slice(n - n_tune, n)
    best, best_cfg = -1.0, (GAMMAS[0], LAMS[0])
    for gam in GAMMAS:
        for lam in LAMS:
            a = acc(gam, lam, tune)
            if a > best:
                best, best_cfg = a, (gam, lam)
    gam, lam = best_cfg

    V, W, bc = fit(gam, lam)
    out = struct.pack("<4i", MAGIC, d, D, C)
    out += mu.astype("<f4").tobytes()
    out += isd.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += u.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff-ridge inference: ./infer weights.bin in.rec N
 * Each record is d bytes of pixel counts; output is one byte, the argmax class (first max wins).
 * Weights (see train.py): <4i magic,d,D,C; f32 mu[d], isd[d], V[D][d], u[D], W[D][C], bc[C]. */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, D, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&D, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x31504652 || d < 1 || D < 1 || C < 1 || C > 256 ||
        nw != 16L + 4L * (2L * d + (long)D * d + D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *isd = mu + d;
    const float *V = isd + d;
    const float *u = V + (long)D * d;
    const float *W = u + D;
    const float *bc = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * D);
    float *xn = malloc(sizeof(float) * d);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xn[j] = ((float)xi[j] - mu[j]) * isd[j];
        for (int q = 0; q < D; q++) {
            float a = u[q];
            const float *v = V + (long)q * d;
            for (int j = 0; j < d; j++) a += v[j] * xn[j];
            z[q] = 0.03952847075208859f * cosf(a); /* sqrt(2/512) */
        }
        for (int c = 0; c < C; c++) s[c] = bc[c];
        for (int q = 0; q < D; q++) {
            float zq = z[q];
            const float *w = W + (long)q * C;
            for (int c = 0; c < C; c++) s[c] += zq * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```