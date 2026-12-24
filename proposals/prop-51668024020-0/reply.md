```hypothesis
Family: "anomaly-feat-logit" — a small hand-crafted feature extractor (spike, level-shift, and spectral descriptors of the de-quantized 64-sample window) fed into a binary logistic regression. Unlike label-linear, which must learn per-byte lookup tables from raw bytes, this family encodes the three known anomaly mechanisms (isolated spike → max |second difference|; level shift → max split-point mean gap; frequency change → out-of-band spectral energy) as 7 robust, scale-invariant scalars, so a tiny linear model trained on 4000 windows should separate classes far better than a 64-input table model, at ~100x lower inference cost. Features are computed identically (double precision, fixed formulas) in numpy and C, so train/infer agree; no seeds or RNG are needed beyond fixed GD iterations, so reproduce passes trivially. Failure mode: if the dev accuracy of the feature logit does not exceed label-linear's (or cost is not clearly lower), the features are not capturing the injected anomaly types and the family should be dropped. Majority floor is ~0.895; we expect ≥0.97.
```

```python
"""Anomaly feature logistic regression (family anomaly-feat-logit).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
De-quantizes 64 byte samples to value scale, computes 7 robust features (spike, level shift,
spectral shape), standardizes them on train, fits binary logistic regression by full-batch GD.
Weights format: int32 magic 0x414E4631, F(=7), C, 0; float32 mu[F], isd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

F = 7
ITERS, LR, L2 = 4000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = np.atleast_2d(X)
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    med = np.median(v, axis=1, keepdims=True)
    mad = np.median(np.abs(v - med), axis=1, keepdims=True)
    sd = 1.4826 * mad
    alt = v.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-6, alt + 1e-6, sd)
    sd = np.maximum(sd, 1e-6)
    vn = v / sd
    d1 = np.abs(np.diff(vn, axis=1))
    d2 = np.abs(np.diff(vn, 2, axis=1))
    f1 = d2.max(axis=1, keepdims=True)
    f2 = d2.mean(axis=1, keepdims=True)
    f7 = d1.mean(axis=1, keepdims=True)
    cs = np.cumsum(vn, axis=1)
    tot = cs[:, -1:]
    f3 = np.zeros((v.shape[0], 1))
    for s in range(8, 57, 4):
        m1 = cs[:, s - 1:s] / s
        m2 = (tot - cs[:, s - 1:s]) / (64 - s)
        f3 = np.maximum(f3, np.abs(m2 - m1))
    vz = vn - vn.mean(axis=1, keepdims=True)
    S = np.abs(np.fft.rfft(vz, axis=1)) ** 2[:, :32]
    E = S.sum(axis=1, keepdims=True) + 1e-12
    k = S.argmax(axis=1)
    rows = np.arange(v.shape[0])
    Sb = S.copy()
    for c in (k - 1, k, k + 1):
        ok = (c >= 0) & (c < 32)
        Sb[rows[ok], c[ok]] = 0.0
    f4 = (E - Sb.sum(axis=1, keepdims=True)) / E
    f5 = Sb.max(axis=1, keepdims=True) / E
    f6 = (k / 31.0)[:, None]
    return np.hstack([f1, f2, f3, f4, f5, f6, f7])


def main():
    json.load(open(sys.argv[1]))
    d = 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    C = 2
    Fm = feats(X)
    mu = Fm.mean(axis=0)
    s = Fm.std(axis=0)
    isd = np.where(s < 1e-9, 0.0, 1.0 / np.maximum(s, 1e-9))
    Z = (Fm - mu) * isd
    n = len(y)
    w = np.zeros(Z.shape[1])
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<4i", 0x414E4631, F, C, 0)
    out += mu.astype("<f8").tobytes() + isd.astype("<f8").tobytes()
    out += np.stack([-w, w]).astype("<f8").tobytes() + np.array([-b, b]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anomaly-feat-logit: ./infer weights.bin in.rec N
 * Recomputes the 7 train-side features per 64-byte window in double precision and applies
 * the exported logistic weights. Output: one byte per record, the argmax class (0/1). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 7
#define D 64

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median(double *a, int n) { /* n even: average middle pair */
    qsort(a, n, sizeof(double), cmpd);
    return n % 2 ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static void features(const unsigned char *xb, double *f) {
    double v[D], cpy[D], vn[D], cs[D], cs0[D];
    for (int t = 0; t < D; t++) v[t] = xb[t] / 255.0 * 8.0 - 4.0;
    memcpy(cpy, v, sizeof(v));
    double med = median(cpy, D);
    for (int t = 0; t < D; t++) cpy[t] = fabs(v[t] - med);
    double sd = 1.4826 * median(cpy, D);
    double mean = 0, var = 0;
    for (int t = 0; t < D; t++) mean += v[t];
    mean /= D;
    for (int t = 0; t < D; t++) var += (v[t] - mean) * (v[t] - mean);
    var = sqrt(var / D);
    if (sd < 1e-6) sd = var + 1e-6;
    if (sd < 1e-6) sd = 1e-6;
    double vm = 0;
    for (int t = 0; t < D; t++) { vn[t] = v[t] / sd; vm += vn[t]; }
    vm /= D;
    double m2 = 0, m1s = 0;
    for (int t = 0; t < D; t++) {
        double d1 = t ? fabs(vn[t] - vn[t - 1]) : 0.0;
        double d2 = t > 1 ? fabs(vn[t] - 2 * vn[t - 1] + vn[t - 2]) : 0.0;
        if (t > 1 && d2 > f[0]) f[0] = d2;
        m1s += d1;
        m2 += d2;
        cs[t] = (t ? cs[t - 1] : 0.0) + vn[t];
        cs0[t] = cs[t] / (t + 1);
    }
    f[1] = m2 / (D - 2);
    f[6] = m1s / (D - 1);
    double best = 0;
    for (int s = 8; s <= 56; s += 4) {
        double gap = fabs((cs[D - 1] - cs[s - 1]) / (D - s) - cs0[s - 1]);
        if (gap > best) best = gap;
    }
    f[2] = best;
    double P[32], E = 0;
    for (int k = 0; k < 32; k++) {
        double re = 0, im = 0, ang = 2.0 * M_PI * k / D;
        for (int t = 0; t < D; t++) {
            double a = vn[t] - vm, th = ang * t;
            re += a * cos(th); im -= a * sin(th);
        }
        P[k] = re * re + im * im;
        E += P[k];
    }
    E += 1e-12;
    int k = 0;
    for (int j = 1; j < 32; j++) if (P[j] > P[k]) k = j;
    double Eb = E, mx = 0;
    for (int j = 0; j < 32; j++)
        if (j < k - 1 || j > k + 1) { Eb -= P[j]; if (P[j] > mx) mx = P[j]; }
    if (Eb < 0) Eb = 0;
    f[3] = Eb / E;
    f[4] = mx / E;
    f[5] = k / 31.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    int F = hd[1], C = hd[3];
    if (F != NF || C != 2 || nw != 16 + (long)sizeof(double) * (2 * F + 2 * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16), *isd = mu + F;
    const double *W = isd + F, *b = W + 2 * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double f[NF] = {0}, s[2] = {b[0], b[1]};
        features(xi, f);
        for (int c = 0; c < C; c++)
            for (int j = 0; j < NF; j++)
                s[c] += W[(long)c * F + j] * ((f[j] - mu[j]) * isd[j]);
        unsigned char best = s[1] > s[0] ? 1 : 0;
        putchar(best);
    }
    return 0;
}
```