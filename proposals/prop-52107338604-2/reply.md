```hypothesis
Random Fourier Features (RFF) approximating an RBF kernel plus a multiclass ridge classifier.
optdigits is smooth and low-dimensional (64-D); exact RBF kernel ridge ("krr") reached 0.9916 but at
~1.6M instr/item. RFF with a few hundred features should approach that accuracy at linear, cheap
inference, beating label-gbdt (0.9791 @ 41743 instr) on accuracy and cost. Settings (D, gamma, lambda)
are chosen on the tuning split (last 20% of train.in in file order), then retrained on all train.
Failure: dev accuracy <= 0.9791 or instructions/item not clearly below label-gbdt.
```

```python
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, math, struct, sys

import numpy as np

SEED = 1
MAGIC = 0x52464631  # 'RFF1'
D_CANDS = [128, 256]
GAMMA_CANDS = [0.001, 0.005, 0.02]
LAM_CANDS = [1e-4, 1e-3, 1e-2]
FRAC_TUNE = 0.20


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i + 4 <= len(data):
        (k,) = struct.unpack_from("<I", data, i)
        if i + 4 + k > len(data):
            break
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_rng(tag):
    return np.random.default_rng([SEED] + [int(t) for t in tag])


def build(Z, y, d, D, C, gamma, lam, tag):
    rng = make_rng(tag)
    Omega = rng.standard_normal((d, D)) * math.sqrt(2.0 * gamma)
    bvec = rng.uniform(0.0, 2.0 * math.pi, D)
    scale = math.sqrt(2.0 / D)
    F = np.cos(Z @ Omega + bvec[None, :]) * scale
    Fa = np.concatenate([F, np.ones((F.shape[0], 1), dtype=np.float64)], axis=1)
    Y = np.zeros((len(y), C), dtype=np.float64)
    Y[np.arange(len(y)), y] = 1.0
    A = Fa.T @ Fa + lam * np.eye(Fa.shape[1])
    W = np.linalg.solve(A, Fa.T @ Y)
    return W, Omega, bvec, scale


def predict(W, Omega, bvec, scale, Z):
    F = np.cos(Z @ Omega + bvec[None, :]) * scale
    Fa = np.concatenate([F, np.ones((F.shape[0], 1), dtype=np.float64)], axis=1)
    return np.argmax(Fa @ W, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = int(card["input"]["bytes"])
    C = int(card["classes"])
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_tr = int(n * (1.0 - FRAC_TUNE))
    Xtr, ytr = X[:n_tr], y[:n_tr]
    Xva, yva = X[n_tr:], y[n_tr:]

    mu = Xtr.mean(axis=0).astype(np.float64)
    sd = Xtr.std(axis=0).astype(np.float64)
    sd[sd <= 0.0] = 1.0
    Ztr = (Xtr.astype(np.float64) - mu) / sd
    Zva = (Xva.astype(np.float64) - mu) / sd

    best = None
    for D in D_CANDS:
        for gamma in GAMMA_CANDS:
            for lam in LAM_CANDS:
                W, Omega, bvec, scale = build(Ztr, ytr, d, D, C, gamma, lam,
                                              ("cfg", D, gamma, lam))
                acc = float(np.mean(predict(W, Omega, bvec, scale, Zva) == yva))
                if best is None or acc > best[0]:
                    best = (acc, D, gamma, lam)
    _, D, gamma, lam = best

    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd <= 0.0] = 1.0
    Z = (X.astype(np.float64) - mu) / sd
    W, Omega, bvec, scale = build(Z, y, d, D, C, gamma, lam, ("final", D, gamma, lam))

    out = struct.pack("<4i", MAGIC, d, D, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Omega.astype("<f4").tobytes()
    out += bvec.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Random Fourier Features (RBF approximation) + multiclass ridge: ./infer weights.bin in.rec N
 * Format (see train.py): int32 magic 0x52464631, d, D, C; float32 mean[d], std[d],
 * Omega[d*D] (pre-scaled by sqrt(2*gamma)), b[D], W[(D+1)*C] (row u<D: feature u; row D: bias).
 * Output: N records, each one byte argmax class (first max wins). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC 0x52464631

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (*n && fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | ((uint32_t)buf[*pos + 1] << 8) |
                 ((uint32_t)buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + (long)k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {(unsigned char)(k & 255), (unsigned char)((k >> 8) & 255),
                          (unsigned char)((k >> 16) & 255), (unsigned char)((k >> 24) & 255)};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != (int32_t)MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d < 1 || D < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long need = 16 + 4L * ((long)d + (long)d + (long)d * (long)D + (long)D +
                           ((long)D + 1L) * (long)C);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *stdp = mean + d;
    const float *Omega = stdp + d;
    const float *bvec = Omega + (long)d * D;
    const float *W = bvec + D;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xv = malloc(sizeof(float) * (size_t)d);
    float *z = malloc(sizeof(float) * (size_t)D);
    float *sc = malloc(sizeof(float) * (size_t)C);
    if (!xv || !z || !sc) { fprintf(stderr, "alloc\n"); return 3; }
    float isqrt = sqrtf(2.0f / (float)D);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            float m = mean[j];
            float s2 = stdp[j];
            if (s2 == 0.0f) s2 = 1.0f;
            xv[j] = (v - m) / s2;
        }
        for (int u = 0; u < D; u++) {
            float s = bvec[u];
            for (int j = 0; j < d; j++) s += xv[j] * Omega[(long)j * D + u];
            z[u] = cosf(s) * isqrt;
        }
        for (int c = 0; c < C; c++) sc[c] = W[(long)D * C + c];
        for (int u = 0; u < D; u++) {
            float zu = z[u];
            for (int c = 0; c < C; c++) sc[c] += zu * W[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```