```hypothesis
Family: label-difflog — logistic regression on handcrafted temporal-difference features (raw z-scored samples, first and second differences, plus window scalars like max|d1|, std of d1/d2, range), trained with class-weighted full-batch Adam.
Why: the three anomaly types are exactly what difference features expose — spikes produce huge |d1|,|d2|; level shifts produce a sustained one-sided d1; frequency changes raise d2 energy — while the carrier sinusoid is nearly linear, so differences are almost pure anomaly signal. A linear model on these features should beat label-linear on raw bytes, and inference is a single dot product (~195 flops), cheaper than a 64x256 table lookup.
Falsification: if dev accuracy of difflog does not exceed label-linear (or match it at lower ns/item), the difference features add nothing beyond the per-byte table and the family fails.
```

```python
"""label-difflog: class-weighted logistic regression on temporal-difference features.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Features per 64-byte window: z-scaled samples (64), first diffs (63), second diffs (62),
scalars [max|x|, max|d1|, std d1, max|d2|, std d2, x range] = D = 195.
Weights: int32 magic 0x46455431, D; float32 mu[D], sd[D], w[D], bias. score = w.(f-mu)/sd + bias; label 1 iff score > 0."""
import json, struct, sys

import numpy as np

SEED, EPOCHS, LR, L2 = 1, 400, 0.05, 1e-3
MAGIC = 0x46455431


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, n=2, axis=1)
    sc = np.stack([
        np.abs(x).max(1), np.abs(d1).max(1), d1.std(1),
        np.abs(d2).max(1), d2.std(1), x.max(1) - x.min(1),
    ], axis=1)
    return np.concatenate([x, d1, d2, sc], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    n, D = F.shape
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-6] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    # class weights to handle 10% positives
    cw = np.array([n / (2.0 * (y == 0).sum()), n / (2.0 * (y == 1).sum())])
    sw = cw[y]
    rng = np.random.default_rng(SEED)
    w = np.zeros(D)
    b = 0.0
    m = np.zeros(D)
    v = np.zeros(D)
    mb = vb = 0.0
    for t in range(1, EPOCHS + 1):
        s = Z @ w + b
        # logistic loss gradient with class weights + L2
        p = 1.0 / (1.0 + np.exp(-s))
        g = (sw * (p - y)) @ Z / n + L2 * w
        gb = (sw * (p - y)).sum() / n
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, D)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-difflog inference: ./infer weights.bin in.rec N
 * Recomputes the same difference features as train.py and thresholds a linear score.
 * Weights: int32 magic 0x46455431, D; float32 mu[D], sd[D], w[D]; float bias. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 195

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
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != (long)(8 + 4 * 3 * D + 4) || memcmp(wb, &(int32_t){0x46455431}, 4) != 0) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d; memcpy(&d, wb + 4, 4);
    if (d != D) { fprintf(stderr, "bad feature dim\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + D;
    const float *w = sd + D;
    float bias; memcpy(&bias, wb + 8 + 12 * D, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double f[D];
        double xx[64];
        for (int j = 0; j < 64; j++) xx[j] = (double)r[j] * (8.0 / 255.0) - 4.0;
        for (int j = 0; j < 64; j++) f[j] = xx[j];
        double d1[63], d2[62];
        double mx1 = 0, s1 = 0, mx2 = 0, s2 = 0, mn = xx[0], mx = xx[0];
        for (int j = 0; j < 63; j++) {
            d1[j] = xx[j + 1] - xx[j];
            if (fabs(d1[j]) > mx1) mx1 = fabs(d1[j]);
            s1 += d1[j] * d1[j];
        }
        for (int j = 0; j < 62; j++) {
            d2[j] = d1[j + 1] - d1[j];
            if (fabs(d2[j]) > mx2) mx2 = fabs(d2[j]);
            s2 += d2[j] * d2[j];
        }
        for (int j = 0; j < 63; j++) f[64 + j] = d1[j];
        for (int j = 0; j < 62; j++) f[127 + j] = d2[j];
        for (int j = 0; j < 64; j++) { if (xx[j] < mn) mn = xx[j]; if (xx[j] > mx) mx = xx[j]; }
        f[189] = fabs(xx[0]); for (int j = 1; j < 64; j++) if (fabs(xx[j]) > f[189]) f[189] = fabs(xx[j]);
        f[190] = mx1; f[191] = sqrt(s1 / 63.0);
        f[192] = mx2; f[193] = sqrt(s2 / 62.0);
        f[194] = mx - mn;
        double s = bias;
        for (int j = 0; j < D; j++) s += (double)w[j] * (f[j] - (double)mu[j]) / (double)sd[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```