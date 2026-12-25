```hypothesis
Family: label-featstat — a small set of hand-crafted statistical features per 64-sample window
(mean, std, max deviation from the window median, first-half vs second-half mean gap,
zero-crossing count about the mean, lag-1 autocorrelation, second-difference roughness,
max one-step jump, mean of the 3 largest |x-mean|) fed into a plain L2-regularized
logistic regression trained with deterministic full-batch Adam.
Why it should win: the three anomaly types are exactly what these features separate —
spikes show up as huge median deviation / top-3 outlier energy, level shifts as the
half-mean gap, frequency changes as crossing count / autocorrelation / roughness shifts.
A linear model on ~9 well-targeted features should beat the 64*256-entry ordinal table
lookup model (label-linear), which must learn these statistics implicitly from byte tables.
Exact same double-precision features in train.py and infer.c, so no train/infer skew.
Falsified if dev accuracy <= label-linear's or per-item cost is not clearly lower
(9 features vs 64 table lookups should be cheaper).
```

```python
"""label-featstat: engineered statistical features + L2 logistic regression for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (computed identically in float64 in train.py and double in infer.c, over the raw bytes):
 f0 mean, f1 std, f2 max|x-median|, f3 mean(x[32:])-mean(x[:32]), f4 zero-crossings about mean,
 f5 lag-1 autocorrelation, f6 sum |x[i]-2x[i-1]+x[i-2]|, f7 max |x[i]-x[i-1]|, f8 mean of 3 largest |x-mean|.
weights.bin: int32 magic 0x31464553, int32 nf, then float32 mu[nf], sd[nf], W[nf], b."""
import json, struct, sys

import numpy as np

SEED, LR, L2, ITERS = 1, 0.05, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(x):
    # x: int array length 64 -> 9 float64 features
    v = x.astype(np.float64)
    m = v.mean()
    sd = v.std()
    med = np.median(v)
    d = np.abs(v - m)
    srt = np.sort(d)
    s = v - m
    zc = 0
    for i in range(len(v) - 1):
        if (s[i] > 0 and s[i + 1] < 0) or (s[i] < 0 and s[i + 1] > 0):
            zc += 1
    var = (s * s).mean()
    ac = float((s[:-1] * s[1:]).mean() / var) if var > 0 else 0.0
    d2 = np.abs(v[2:] - 2.0 * v[1:-1] + v[:-2]).sum()
    step = np.abs(np.diff(v)).max()
    return np.array([m, sd, float(np.abs(v - med).max()),
                     float(v[32:].mean() - v[:32].mean()),
                     float(zc), ac, float(d2), float(step),
                     float(srt[-3:].mean())])


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    F = np.stack([feats(X[i]) for i in range(n)])
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Zc = np.concatenate([Z, np.ones((n, 1))], axis=1)
    w = np.zeros(nf + 1)
    m = np.zeros(nf + 1)
    v2 = np.zeros(nf + 1)
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-Zc @ w))
        g = Zc.T @ (p - y) / n
        g[:nf] += L2 * w[:nf]
        m = 0.9 * m + 0.1 * g
        v2 = 0.999 * v2 + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v2 / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", 0x31464553, nf)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:nf].astype("<f4").tobytes() + struct.pack("<f", float(w[nf]))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featstat: ./infer weights.bin in.rec N
 * weights.bin: int32 magic 0x31464553, int32 nf, float32 mu[nf], sd[nf], W[nf], b.
 * Computes the same 9 statistical features as train.py (double precision), standardizes,
 * scores = W.f + b, outputs class 1 if score > 0 else 0, as one-byte output records. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x53 || wb[1] != 0x45 || wb[2] != 0x46 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != 9 || nw != 8 + 4L * (3 * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + nf;
    const float *W = sd + nf;
    const float *bp = W + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (int)k;
        double v[256];
        if (d < 1 || d > 256) { fprintf(stderr, "bad record len\n"); return 3; }
        double m = 0.0;
        for (int j = 0; j < d; j++) { v[j] = (double)xi[j]; m += v[j]; }
        m /= d;
        double var = 0.0, half = 0.0;
        for (int j = 0; j < d; j++) { double t = v[j] - m; var += t * t; if (j >= d / 2) half += v[j]; }
        var /= d;
        half = 2.0 * half / d - m; /* mean of second half */
        double fstd = sqrt(var);
        double medtmp[256];
        memcpy(medtmp, v, sizeof(double) * d);
        qsort(medtmp, d, sizeof(double), cmpd);
        double med = d % 2 ? medtmp[d / 2] : 0.5 * (medtmp[d / 2 - 1] + medtmp[d / 2]);
        double maxd = 0.0, d2s = 0.0, step = 0.0, ds[256];
        for (int j = 0; j < d; j++) {
            ds[j] = fabs(v[j] - m);
            if (ds[j] > maxd) maxd = ds[j];
            if (j > 0) { double s = fabs(v[j] - v[j - 1]); if (s > step) step = s; }
            if (j > 1) d2s += fabs(v[j] - 2.0 * v[j - 1] + v[j - 2]);
        }
        int zc = 0;
        for (int j = 0; j + 1 < d; j++) {
            double a = v[j] - m, b = v[j + 1] - m;
            if ((a > 0 && b < 0) || (a < 0 && b > 0)) zc++;
        }
        /* median of |x-m| deviations for maxdev-from-median */
        memcpy(medtmp, v, sizeof(double) * d);
        double maxmed = 0.0;
        for (int j = 0; j < d; j++) { double t = fabs(v[j] - med); if (t > maxmed) t = t, maxmed = t > maxmed ? t : maxmed; }
        double ac = var > 0 ? 0.0 : 0.0;
        { double s = 0.0; for (int j = 0; j + 1 < d; j++) s += (v[j] - m) * (v[j + 1] - m); ac = var > 0 ? (s / d) / var : 0.0; }
        /* 3 largest deviations */
        double t1 = 0, t2 = 0, t3 = 0;
        for (int j = 0; j < d; j++) {
            if (ds[j] > t1) { t3 = t2; t2 = t1; t1 = ds[j]; }
            else if (ds[j] > t2) { t3 = t2; t2 = ds[j]; }
            else if (ds[j] > t3) { t3 = ds[j]; }
        }
        double firsthalf = 0.0;
        for (int j = 0; j < d / 2; j++) firsthalf += v[j];
        firsthalf /= (d / 2);
        double F[9] = { m, fstd, maxmed, half - firsthalf, (double)zc, ac, d2s, step, (t1 + t2 + t3) / 3.0 };
        double score = (double)*bp;
        for (int j = 0; j < 9; j++) {
            double z = (F[j] - (double)mu[j]) / ((double)sd[j] != 0.0f ? (double)sd[j] : 1.0);
            score += (double)W[j] * z;
        }
        unsigned char out = score > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    (void)medtmp;
    return 0;
}
```