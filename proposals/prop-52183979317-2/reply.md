```hypothesis
Family: label-featlog — a fixed nonlinear feature extractor tuned for injected-anomaly windows, followed by L2 logistic
regression. Features (computed from the dequantized 64-sample series x): mean, std, max |second difference|, second
largest |second difference|, mean |first difference|, mean of squared second differences, and a CUSUM statistic
max |cumsum(x - mean)| / max(std, eps). These directly target the three anomaly types: spikes blow up the second
differences, level shifts blow up CUSUM, frequency changes raise the difference energies — while a smooth noisy
sinusoid keeps them bounded. A linear model on these few hand-designed statistics should separate the classes far
better than a per-byte linear table, which must learn temporal structure implicitly, at near-zero inference cost
(a few dozen flops per item vs. 64 table lookups × C). Falsification: if dev accuracy is at or below the
label-linear dev accuracy (or the 0.895 majority floor), the feature set does not capture the injected anomalies and
the family should be dropped.
```

```python
"""label-featlog: fixed anomaly-statistics features + L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no rng)
Features from dequantized series x = b/255*8-4 (d bytes):
 0 mean(x)                       5 mean |d2|
 1 std(x)                        6 mean d2^2
 2 max |d2| (d2 = 2nd diff)      7 CUSUM max|cumsum(x-mean)| / max(std,eps)
 3 2nd largest |d2|
 4 mean |d1|
Standardized, then full-batch Adam logistic regression, L2, fixed iterations.
Weights: int32 magic 0x46454131, int32 F; float32 mu[F], sd[F], w[F], b."""
import json, struct, sys

import numpy as np

MAGIC = 0x46454131
LR, L2, ITERS = 0.05, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    ad2 = np.abs(d2)
    mean = x.mean(axis=1)
    sd = x.std(axis=1)
    part = np.partition(ad2, -2, axis=1)
    cs = np.cumsum(x - mean[:, None], axis=1)
    cusum = np.abs(cs).max(axis=1) / np.maximum(sd, 1e-9)
    return np.column_stack([
        mean, sd,
        ad2.max(axis=1), part[:, -2],
        np.abs(d1).mean(axis=1),
        ad2.mean(axis=1),
        (d2 ** 2).mean(axis=1),
        cusum,
    ])


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    n, f = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(f)
    b = 0.0
    m = np.zeros(f); v = np.zeros(f); mb = vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, f)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog inference: ./infer weights.bin in.rec N
 * Recomputes the same 8 anomaly statistics per record and applies the logistic model.
 * Weights: int32 magic 0x46454131, int32 F; float64 mu[F], sd[F], w[F], bias. Output: 1 byte per record. */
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

/* feature 0..7 for a series x[0..n-1] (x = byte/255*8-4), matching train.py */
static void compute_feats(const double *x, int n, double *f) {
    double mean = 0.0;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
    double var = 0.0;
    for (int i = 0; i < n; i++) { double t = x[i] - mean; var += t * t; }
    var /= n;
    double sd = sqrt(var);
    /* first and second differences */
    int n1 = n - 1, n2 = n - 2;
    double sum_ad1 = 0.0, max_ad2 = 0.0, second_ad2 = 0.0, sum_d2 = 0.0, sum_ad2 = 0.0;
    double prev1 = 0.0, prev2 = 0.0;
    for (int i = 0; i < n1; i++) {
        double d1 = x[i + 1] - x[i];
        sum_ad1 += fabs(d1);
        if (i < n2) {
            double d2 = x[i + 2] - 2.0 * x[i + 1] + x[i];
            double a = fabs(d2);
            if (i == 0) { prev1 = a; prev2 = a; }
            else {
                if (a > prev1) { second_ad2 = prev1; prev1 = a; }
                else if (a > prev2) { second_ad2 = a; }
            }
            if (a > max_ad2) max_ad2 = a;
            sum_d2 += d2 * d2;
            sum_ad2 += a;
        }
    }
    /* CUSUM: max |cumsum(x-mean)| normalized by std */
    double cs = 0.0, mc = 0.0;
    for (int i = 0; i < n; i++) {
        cs += x[i] - mean;
        double a = fabs(cs);
        if (a > mc) mc = a;
    }
    f[0] = mean;
    f[1] = sd;
    f[2] = max_ad2;
    f[3] = second_ad2;
    f[4] = sum_ad1 / (n1 > 0 ? n1 : 1);
    f[5] = sum_ad2 / (n2 > 0 ? n2 : 1);
    f[6] = sum_d2 / (n2 > 0 ? n2 : 1);
    f[7] = mc / (sd > 1e-9 ? sd : 1e-9);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x41 || wb[2] != 0x45 || wb[3] != 0x46) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F;
    memcpy(&F, wb + 4, 4);
    if (F != 8 || nw != 8 + (long)F * 8 * 3 + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8), *sd = mu + F, *w = sd + F;
    double bias;
    memcpy(&bias, w + F, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xf = malloc(sizeof(double) * 64);
    double *fv = malloc(sizeof(double) * 8);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k < 3) { fprintf(stderr, "item %ld too short (%u bytes)\n", i, k); return 3; }
        if ((long)k > 64) { fprintf(stderr, "item %ld too long (%u bytes)\n", i, k); return 3; }
        int n = (int)k;
        for (int j = 0; j < n; j++) xf[j] = r[j] / 255.0 * 8.0 - 4.0;
        compute_feats(xf, n, fv);
        double z = bias;
        for (int j = 0; j < F; j++) {
            double s = sd[j] > 1e-9 ? sd[j] : 1.0;
            z += w[j] * ((fv[j] - mu[j]) / s);
        }
        unsigned char cls = z > 0.0 ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```