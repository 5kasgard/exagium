```hypothesis
Family: label-ridge-quad — one-vs-all ridge regression on quadratic pixel features (raw counts
plus all pixel products), solved in closed form (no RNG, so byte-identical weights are trivial).
Why: optdigits is nearly linearly separable after a quadratic lift (best reported simple
quadratic/KNN classifiers reach ~97.8-98.5% on the UCI split), and the closed-form solution uses
the 2867 training items fully rather than stochastic minibatches, so it should land at or above
label-gbdt (0.9791) without any tuning instability. Regularization strength is chosen on the card's
tuning split (last 20% of train.in) only, then refit on all of train. Inference is pure table
lookups + float adds (no hidden layer), so cost should be near label-gbdt's ~42k Ir/item and well
below label-knn. Falsification: if tuning-split accuracy of the best lambda stays below ~0.975
(quadratic lift not helping on this split) or dev accuracy < 0.9791 at cost > 50k Ir/item, the
family does not beat the incumbent and should be dropped.
```
```python
"""label-ridge-quad: one-vs-all ridge regression on quadratic pixel features for fixed-size byte
label tasks (optdigits). python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic closed-form least squares (no RNG). Features: x/16 for each pixel, x_i*x_j/256 for
all i<j, plus a bias column. Lambda is chosen on the card's tuning split (last 20% of train.in in
file order), then the model is refit on all of train.in. Weights format: int32 magic 0x52514431,
d, C, 17; float32 LIN[d][17][C], PAIR[d*(d-1)/2][257][C], bias[C]."""
import json, os, struct, sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import numpy as np

MAGIC = 0x52514431
LAMBDAS = [1e-2, 3e-2, 1e-1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    F = X.astype(np.float64) / 16.0
    cols = [F]
    for i in range(d):
        for j in range(i + 1, d):
            cols.append((F[:, i] * F[:, j])[:, None])
    cols.append(np.ones((n, 1)))
    return np.concatenate(cols, axis=1)


def fit(Phi, y, C, lam):
    k = Phi.shape[1]
    A = Phi.T @ Phi + lam * np.eye(k)
    Y = np.zeros((Phi.shape[0], C))
    Y[np.arange(len(y)), y] = 1.0
    return np.linalg.solve(A, Phi.T @ Y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Phi = features(X)
    ntr = n - n // 5  # last 20% in file order is the tuning split

    best_lam, best_acc = LAMBDAS[0], -1.0
    for lam in LAMBDAS:
        W = fit(Phi[:ntr], y[:ntr], C, lam)
        s = Phi[ntr:] @ W
        acc = float((s.argmax(axis=1) == y[ntr:]).mean())
        if acc > best_acc:
            best_lam, best_acc = lam, acc

    W = fit(Phi, y, C, best_lam).astype(np.float64)
    Wl = W[:d]                       # linear weights
    Wp = W[d:d + d * (d - 1) // 2]   # pair weights
    Wb = W[-1]                       # bias

    lin = (Wl[None, :, :] * (np.arange(17, dtype=np.float64)[:, None, None] / 16.0))
    lin = np.transpose(lin, (1, 0, 2))  # [d][17][C]
    pair = (Wp[None, :, :] * (np.arange(257, dtype=np.float64)[:, None, None] / 256.0))
    pair = np.transpose(pair, (1, 0, 2))  # [npair][257][C]

    out = struct.pack("<4i", MAGIC, d, C, 17)
    out += lin.astype("<f4").tobytes()
    out += pair.astype("<f4").tobytes()
    out += Wb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-ridge-quad inference: ./infer weights.bin in.rec N
 * Features: per-pixel value v (0..16) -> LIN[j][v]; per pair i<j product p = xi*xj (0..256) ->
 * PAIR[t][p]; plus bias. Score per class is a sum of float32 table rows; argmax (first max wins).
 * Output: N records, each 1 byte (4-byte LE length 1, then the class byte). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, dh, ch, lh;
    memcpy(&mg, wb, 4); memcpy(&dh, wb + 4, 4); memcpy(&ch, wb + 8, 4); memcpy(&lh, wb + 12, 4);
    const int32_t MAGIC = 0x52514431;
    if (mg != MAGIC || dh < 1 || dh > 4096 || ch < 1 || ch > 256 || lh != 17) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    int d = dh, C = ch;
    long npair = (long)d * (d - 1) / 2;
    long want = 16L + 4L * (long)C * ((long)d * 17 + npair * 257 + 1);
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *lin = (const float *)(wb + 16);
    const float *pair = lin + (long)d * 17 * C;
    const float *bias = pair + npair * 257 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = bias[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j] < 16 ? xi[j] : 16;
            const float *t = lin + ((long)j * 17 + v) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        long t = 0;
        for (int a = 0; a < d; a++)
            for (int b = a + 1; b < d; b++, t++) {
                int p = xi[a] * xi[b];
                const float *w = pair + (t * 257 + p) * C;
                for (int c = 0; c < C; c++) acc[c] += w[c];
            }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        fputc(1, stdout); fputc(0, stdout); fputc(0, stdout); fputc(0, stdout);
        fputc(best, stdout);
    }
    return 0;
}
```