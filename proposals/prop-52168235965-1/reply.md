```hypothesis
Family: label-difflog — logistic regression on temporal-derivative features (raw decode, first and second
differences, plus their absolute values), not on raw bytes alone.
Why: the anomalies are local, time-domain events — an injected spike produces a huge second difference at one
position, a level shift gives a sustained first-difference step, a frequency change alters |d1| patterns. A linear
model on raw z-scored bytes (label-linear) must detect a spike whose position varies per window, which a per-position
linear table cannot do; per-position derivative features with abs values make these events nearly linearly separable.
Training is weighted logistic regression (class weight neg/pos) with Adam, deterministic, tiny cost.
Inference is ~314 multiply-adds per item, cheaper than an MLP and comparable to label-linear.
Falsification: if dev accuracy of difflog is <= label-linear's dev accuracy (or below the 0.895 majority floor),
the derivative features do not capture the injected anomalies and the family should be dropped.
```

```python
"""label-difflog: weighted logistic regression on temporal-derivative features for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread, stdlib+numpy)
Features per window of d bytes, decoded x = b*8/255 - 4: raw x (d), first diffs d1 (d-1), second diffs d2 (d-2),
|d1| (d-1), |d2| (d-2). Standardized by training mean/sd. Weighted logistic (positive class weight = neg/pos),
full-batch Adam, fixed seed. Weights file: magic "ADIF", int32 nf, float32 bias, then float32 mu[nf], sd[nf], w[nf]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, struct, sys
import numpy as np

SEED, LR, ITERS = 1, 0.05, 600


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    return np.concatenate([x, d1, d2, np.abs(d1), np.abs(d2)], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    n, nf = F.shape
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    wpos = (n - y.sum()) / max(y.sum(), 1.0)
    sw = np.where(y > 0.5, wpos, 1.0)
    sw /= sw.sum()
    rng = np.random.default_rng(SEED)
    w = np.zeros(nf); b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf); mb = vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = sw * (p - y)
        gw = Z.T @ g
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4sif", b"ADIF", nf, np.float32(b)) + \
        mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-difflog inference: ./infer weights.bin in.rec N
 * Features mirror train.py: decode x = b*8/255 - 4; raw, d1, d2, |d1|, |d2|, standardized, linear score.
 * Weights: magic "ADIF", int32 nf, float32 bias, float32 mu[nf], sd[nf], w[nf]. Output: one byte per record. */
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
    if (nw < 12 || memcmp(wb, "ADIF", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    float biasf;
    memcpy(&biasf, wb + 8, 4);
    if (nf < 1 || nw != 12 + 12L * nf) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + nf, *w = sd + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * nf);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (nf + 5) / 5; /* d + (d-1) + (d-2) + (d-1) + (d-2) = 5d - 5 */
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double xv[256];
        for (int j = 0; j < d; j++) xv[j] = xi[j] * (8.0 / 255.0) - 4.0;
        int o = 0;
        for (int j = 0; j < d; j++) f[o++] = xv[j];
        for (int j = 0; j + 1 < d; j++) f[o++] = xv[j + 1] - xv[j];
        for (int j = 0; j + 2 < d; j++) f[o++] = xv[j + 2] - 2.0 * xv[j + 1] + xv[j];
        for (int j = 0; j + 1 < d; j++) f[o++] = fabs(xv[j + 1] - xv[j]);
        for (int j = 0; j + 2 < d; j++) f[o++] = fabs(xv[j + 2] - 2.0 * xv[j + 1] + xv[j]);
        double s = biasf;
        for (int j = 0; j < nf; j++) s += w[j] * (f[j] - mu[j]) / sd[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```