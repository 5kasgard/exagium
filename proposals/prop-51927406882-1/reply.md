```hypothesis
Family: label-diffs-logit — logistic regression on per-window temporal-difference features.
Raw-byte linear models (label-linear) see only the sample value; the three injected anomaly types
(spike = isolated large second difference, level shift = sustained first-difference jump, frequency
change = change in second-difference statistics) are all far more separable in the sequence's first
and second differences of the z-scored signal. The family: per record compute z-scores (using the
record's own mean/std, computed identically in Python float64 and C double), take z, dz, and d2z
(64 + 63 + 62 = 189 features), and train a softmax logistic layer with Adam (fixed seed, single
thread). Weights are F x C floats plus bias; infer.c recomputes the features per record and scores
with plain dot products — cost is ~3 dot products of length ~64/63/62 per class, cheaper than a
hidden layer and comparable to label-linear's 64 table lookups x C. Falsification: if dev accuracy
is not above label-linear's (e.g. its ~0.90 vs majority 0.895), or the two-class decision margins
prove too sensitive to float differences between train and infer, the family fails and should be
dropped in favour of a per-byte-table formulation.
```

```python
"""label-diffs-logit: softmax logistic regression on temporal-difference features.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Per record: z = (x - mean)/std (population std, std==0 -> 1), features = [z, dz, d2z]
(F = d + 2*(d-1)). Trained with Adam, lr 3e-2, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Weights file: int32 magic 0x41464531, d, F, C; then float32 W[F][C] row-major, then float32 b[C]."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x41464531
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64)
    mu = v.mean(axis=1, keepdims=True)
    sd = v.std(axis=1, keepdims=True)
    sd = np.where(sd == 0.0, 1.0, sd)
    z = (v - mu) / sd
    dz = np.diff(z, axis=1)
    d2 = np.diff(z, 2, axis=1)
    return np.concatenate([z, dz, d2], axis=1).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Fmat = features(X)
    n, F = Fmat.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = Fmat[idx], y[idx]
            S = x @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [x.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, F, C) + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-diffs-logit: ./infer weights.bin in.rec N
 * Per record of d bytes: z-score the samples, form [z, dz, d2z], score each class with a
 * float32 linear layer. Output: one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x41464531, d, F, C; float32 W[F][C], float32 b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x41464531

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 3 || C < 1 || C > 256 || F != d + 2 * (d - 1) ||
        nw != 16 + 4L * ((long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 4), *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *z = malloc(sizeof(double) * d);
    double *f = malloc(sizeof(double) * F);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mu = 0.0, m2 = 0.0;
        for (int j = 0; j < d; j++) mu += xi[j];
        mu /= d;
        for (int j = 0; j < d; j++) { double e = xi[j] - mu; m2 += e * e; }
        double sd = sqrt(m2 / d);
        if (sd == 0.0) sd = 1.0;
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu) / sd;
        for (int j = 0; j < d; j++) f[j] = z[j];
        for (int j = 0; j < d - 1; j++) f[d + j] = z[j + 1] - z[j];
        for (int j = 0; j < d - 2; j++) f[d + (d - 1) + j] = f[d + j + 1] - f[d + j];
        for (int c = 0; c < C; c++) {
            double acc = b[c];
            for (int j = 0; j < F; j++) acc += f[j] * (double)W[(long)j * C + c];
            s[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```