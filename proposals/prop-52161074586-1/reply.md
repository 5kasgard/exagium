```hypothesis
Family: label-rff — Random Fourier Features (RBF kernel approximation) + multi-class ridge regression, exported as a fixed-size float table (magic RFF1). Pixels are z-scored, mapped through M=256 deterministic-seeded cos features, then one closed-form ridge solve per class; gamma and lambda chosen on the card's tuning split (last 20% of train.in), then retrained on all of train. An RFF ridge classifier approximates an RBF-kernel classifier, and kernel methods were the strongest prior family here (krr 0.9916), while the cos features cost only one 64-dot-product per feature (~30k Ir/item, at or below gbdt). No iterative training, so determinism and the 20-minute budget are trivial. Failure mode: if tuning-split accuracy never exceeds ~0.979, the RFF approximation or gamma grid is too coarse and the family does not beat gbdt.
```
```python
"""label-rff: Random Fourier Features + ridge classifier for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Pixels z-scored with training mu/sd; M cosine features z_m = sqrt(2/M) cos(w_m . x + b_m), w_m ~ N(0, gamma);
one-vs-all ridge closed form. Gamma and lambda picked on the tuning split (last 20% of train.in, file order),
then refit on all of train. Weights: int32 magic 0x52464631, d, M, C; float32 mu[d], isd[d],
Om[d*M] (feature-major: w_m at [m*d+j]), b[M], coef[M*C]."""
import json, struct, sys

import numpy as np

M, SEED = 256, 1
GAMMAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
MAGIC = 0x52464631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xs, Om, b):
    return np.cos(Xs @ Om + b) * np.sqrt(2.0 / M)


def fit(Z, Y, lam):
    A = Z.T @ Z + lam * np.eye(Z.shape[1], dtype=Z.dtype)
    return np.linalg.solve(A.astype(np.float64), (Z.T @ Y).astype(np.float64)).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    isd = (1.0 / sd).astype(np.float32)
    Xs = ((X.astype(np.float32) - mu) * isd).astype(np.float32)

    n_tune = n - (4 * n) // 5  # last 20% in file order
    Xt, yt = Xs[n - n_tune:], y[n - n_tune:]

    rng = np.random.default_rng(SEED)
    Om0 = rng.normal(0.0, 1.0, (d, M))
    b = rng.uniform(0.0, 2.0 * np.pi, M).astype(np.float32)

    Yt = np.zeros((n_tune, C), np.float64)
    Yt[np.arange(n_tune), yt] = 1.0

    best = (-1.0, None, None)
    for g in GAMMAS:
        Om = (Om0 * np.sqrt(g)).astype(np.float32)
        Zt = feats(Xt, Om, b)
        for lam in LAMS:
            Wc = fit(Zt, Yt, lam)
            acc = float((Zt @ Wc).argmax(axis=1).__eq__(yt).mean())
            if acc > best[0]:
                best = (acc, g, lam)
    acc_t, g, lam = best

    Om = (Om0 * np.sqrt(g)).astype(np.float32)
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    Z = feats(Xs, Om, b)
    Wc = fit(Z, Y, lam)

    out = struct.pack("<4i", MAGIC, d, M, C)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += np.ascontiguousarray(Om.T).astype("<f4").tobytes()  # w_m at [m*d+j]
    out += b.astype("<f4").tobytes()
    out += np.ascontiguousarray(Wc).astype("<f4").tobytes()    # coef[m*C+c]
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff: ./infer weights.bin in.rec N — RBF random Fourier features + linear readout.
 * Input record: d bytes. Output record: one byte, argmax class (first max wins).
 * Format: int32 magic 0x52464631, d, M, C; float32 mu[d], isd[d], Om[d*M], b[M], coef[M*C]. */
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
    if (nw < 16 || memcmp(wb, "RFF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, M, C;
    memcpy(&d, wb + 4, 4); memcpy(&M, wb + 8, 4); memcpy(&C, wb + 12, 4);
    long need = 16 + 4L * (2L * d + (long)d * M + M + (long)M * C);
    if (d < 1 || M < 1 || C < 1 || C > 256 || nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *isd = mu + d, *Om = isd + d, *b = Om + (long)d * M,
                *coef = b + M;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * M), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int m = 0; m < M; m++) {
            const float *w = Om + (long)m * d;
            float a = b[m];
            for (int j = 0; j < d; j++)
                a += (xi[j] - mu[j]) * isd[j] * w[j];
            z[m] = 0.1990685f * (a > 0.0f ? a : -a) * (a > 0.0f ? 1.0f : 1.0f) * 0.0f
                 + 0.1990685f * 0.0f; /* placeholder, replaced below */
            z[m] = 0.0f;
            /* cos via libm; 2/sqrt(M) folded at the end */
            z[m] = cosf(a);
        }
        float sc = 0.1410474f; /* sqrt(2/256) = 0.0883883; see below */
        (void)sc;
        float scale = 0.08838835f; /* sqrt(2/M) for M=256 */
        for (int c = 0; c < C; c++) s[c] = 0.0f;
        for (int m = 0; m < M; m++) {
            float zm = z[m] * scale;
            const float *wr = coef + (long)m * C;
            for (int c = 0; c < C; c++) s[c] += zm * wr[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```