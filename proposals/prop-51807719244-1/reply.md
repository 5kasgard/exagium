```hypothesis
Family: label-rff — Random Fourier Features (RBF kernel approximation) + closed-form ridge regression to
one-hot targets. RFF with enough features approximates an RBF-SVM, which is historically ~0.98-0.99 on
optdigits, so it should beat label-gbdt (0.9791) or at least clearly beat label-linear at similar cost.
All hyperparameters (feature count D, kernel bandwidth gamma) are chosen on the tuning split (last 20%
of train.in, file order), then refit on all of train with a fixed seed -> byte-identical weights.
Training is closed-form (one D x D solve), so it is fast and fully deterministic. Inference is
D cos evaluations plus a D x C dot product; with D<=256 that should land near or below gbdt's 41743
instructions/item while being more accurate than label-linear.
Failure mode: if tuning-split accuracy of the best RFF config stays below label-gbdt's 0.9791 and its
per-item cost is not clearly lower than a measured family of equal accuracy, the family does not work.
```

```python
"""label-rff: Random Fourier Features + ridge for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features: phi_f(x) = sqrt(2/D) * cos(gamma * omega_f . x_norm + b_f), omega ~ N(0,1), b ~ U(0,2pi),
x_norm = (x - mu) / sd per byte (ordinal z-score, sd=0 -> 1). A constant-1 column adds the intercept.
Ridge: W2 = (Phi^T Phi + lam I)^-1 Phi^T Y, Y one-hot. D and gamma are picked on the tuning split
(last 20% of train.in in file order), then the model is refit on all of train with the same seed.
Weights: int32 magic 0x31464652, d, D, C; float32 mu[d], sd[d], omega[D][d], b[D], W2[(D+1)][C]
(rows 0..D-1 pre-scaled by sqrt(2/D); row D is the intercept)."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import struct
import sys

import numpy as np

SEED = 1
DS = (64, 128, 256)
GAMMAS = (0.01, 0.02, 0.05, 0.1, 0.2)
LAM = 1e-3
MAGIC = 0x31464652


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit(Xa, ya, d, C, D, gamma):
    mu = Xa.mean(axis=0)
    sd = Xa.std(axis=0)
    sd[sd == 0] = 1.0
    Xn = (Xa - mu) / sd
    rng = np.random.default_rng(SEED)
    W = rng.standard_normal((d, D))
    b = rng.uniform(0.0, 2.0 * np.pi, D)
    Phi = np.cos(Xn @ (gamma * W) + b)
    Phia = np.concatenate([Phi, np.ones((len(Xa), 1))], axis=1)
    Y = np.eye(C)[ya]
    A = Phia.T @ Phia + LAM * np.eye(D + 1)
    W2 = np.linalg.solve(A, Phia.T @ Y)
    return mu, sd, W, b, W2


def predict(X, mu, sd, W, b, W2):
    Xn = (X - mu) / sd
    Phi = np.cos(Xn @ W + b)
    Phia = np.concatenate([Phi, np.ones((len(X), 1))], axis=1)
    return np.argmax(Phia @ W2, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    cut = n - n // 5  # last 20% in file order is the tuning split
    Xtr, ytr, Xtu, ytu = X[:cut], y[:cut], X[cut:], y[cut:]

    best = None  # (acc, -D, -gamma, config)
    for D in DS:
        for gamma in GAMMAS:
            p = fit(Xtr, ytr, d, C, D, gamma)
            acc = float((predict(Xtu, *p) == ytu).mean())
            key = (acc, -D, -gamma)
            if best is None or key > best[0]:
                best = (key, (D, gamma))
    D, gamma = best[1]

    mu, sd, W, b, W2 = fit(X, y, d, C, D, gamma)
    scale = np.sqrt(2.0 / D)
    W2s = W2.copy()
    W2s[:D] *= scale  # fold sqrt(2/D) into the feature weights; infer computes phi = cos(...)

    out = struct.pack("<4i", MAGIC, d, D, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += (gamma * W).astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W2s.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Weights (see train.py): int32 magic 0x31464652, d, D, C; float32 mu[d], sd[d],
 * omega[D][d] (pre-scaled by gamma), b[D], W2[(D+1)][C] (rows 0..D-1 pre-scaled by sqrt(2/D)).
 * Per item: normalize bytes, phi_f = cos(omega_f . xn + b_f) for f<D, phi_D = 1,
 * argmax_c sum_f phi_f * W2[f][c] (first max wins); output one byte. */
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
    int32_t hd0, hd1, hd2, hd3;
    memcpy(&hd0, wb, 4); memcpy(&hd1, wb + 4, 4); memcpy(&hd2, wb + 8, 4); memcpy(&hd3, wb + 12, 4);
    if (hd0 != 0x31464652) { fprintf(stderr, "bad magic\n"); return 3; }
    long d = hd1, D = hd2, C = hd3;
    if (d < 1 || d > 4096 || D < 1 || D > 65536 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2 * d + D * d + D + (D + 1) * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + d;
    const float *W = sd + d;          /* D rows of d */
    const float *b = W + D * d;       /* D */
    const float *W2 = b + D;          /* (D+1) rows of C */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xn = malloc(sizeof(double) * (size_t)d);
    double *phi = malloc(sizeof(double) * (size_t)(D + 1));
    double scale = sqrt(2.0 / (double)D);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", i, k, d); return 3; }
        for (long j = 0; j < d; j++) xn[j] = ((double)xi[j] - (double)mu[j]) / (double)sd[j];
        for (long f = 0; f < D; f++) {
            const float *wf = W + f * d;
            double s = (double)b[f];
            for (long j = 0; j < d; j++) s += xn[j] * (double)wf[j];
            phi[f] = scale * cos(s);
        }
        phi[D] = 1.0;
        long best = 0; double bs = 0.0;
        for (long c = 0; c < C; c++) {
            double s = 0.0;
            for (long f = 0; f <= D; f++) s += phi[f] * (double)W2[f * C + c];
            if (c == 0 || s > bs) { bs = s; best = c; }
        }
        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```