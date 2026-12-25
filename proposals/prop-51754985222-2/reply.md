```hypothesis
Family: label-anofeat — logistic regression on ~20 hand-crafted anomaly features of the 64-sample window
(moments, extreme-byte counts, first/second-difference stats, split-mean level shifts at d/4,d/2,3d/4 and
best split, zero-crossing counts per half, deviation from a 5-sample moving average, 8-sample trend, lag-1
correlation). The three injected anomaly types (±8 sd spike, +6 sd level shift, frequency change) each map
to a distinct low-dimensional signature: spikes saturate bytes and blow up second differences / movavg
residuals; level shifts appear in split-mean features; frequency changes change zero-crossing balance and
lag-1 correlation. A raw-byte linear model (label-linear) must learn these from 64 table lookups; explicit
features should reach higher dev accuracy at ~1/10 the inference cost (one O(d) feature pass vs 64×C table
adds). A negative result: if dev accuracy of anofeat ≤ label-linear (or the majority floor of ~0.895),
the engineered features are missing the anomaly signature and the family should be dropped.
```

```python
"""label-anofeat: logistic regression over hand-crafted anomaly features for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features (computed identically in infer.c): mean, std, min, max, count(b==0), count(b==255),
mean/max |first diff|, mean/max |second diff|, |mean-split| at d/4, d/2, 3d/4, zero crossings of (x-mean),
|zero-crossings first half - second half|, max/mean |x - movavg5|, count(|x-movavg5|>2),
trend mean(last8)-mean(first8), max over splits s in [8,d-8] of |mean(x[:s])-mean(x[s:])|, lag-1 correlation.
Standardized by train stats; L2-regularized logistic fit by full-batch Newton (IRLS), 30 iterations.
Weights: int32 magic 0x31464F41, d, k (= nfeat+1 bias); float64 fmean[k], fstd[k], w[k]."""
import json, struct, sys

import numpy as np

MAGIC = 0x31464F41
LAM = 1e-3
ITERS = 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(B):
    B = B.astype(np.int64)
    x = B.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    F = []
    F.append(x.mean(1))
    F.append(x.std(1))
    F.append(x.min(1))
    F.append(x.max(1))
    F.append((B == 0).sum(1).astype(np.float64))
    F.append((B == 255).sum(1).astype(np.float64))
    fd = np.diff(x, axis=1)
    F.append(np.abs(fd).mean(1))
    F.append(np.abs(fd).max(1))
    sd2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    F.append(np.abs(sd2).mean(1))
    F.append(np.abs(sd2).max(1))
    for s in (d // 4, d // 2, 3 * d // 4):
        F.append(np.abs(x[:, s:].mean(1) - x[:, :s].mean(1)))
    dm = x - x.mean(1, keepdims=True)
    pr = dm[:, :-1] * dm[:, 1:]
    F.append((pr < 0).sum(1).astype(np.float64))
    h = d // 2
    zcA = (dm[:, :h - 1] * dm[:, 1:h] < 0).sum(1) if h > 1 else np.zeros(n, np.int64)
    zcB = (dm[:, h:-1] * dm[:, h + 1:] < 0).sum(1) if h >= 1 and d - h > 1 else np.zeros(n, np.int64)
    F.append(np.abs(zcA - zcB).astype(np.float64))
    acc = np.zeros_like(x)
    for i in range(d):
        lo, hi = max(0, i - 2), min(d, i + 3)
        acc[:, i] = x[:, lo:hi].mean(1)
    e = np.abs(x - acc)
    F.append(e.max(1))
    F.append(e.mean(1))
    F.append((e > 2.0).sum(1).astype(np.float64))
    F.append(x[:, -8:].mean(1) - x[:, :8].mean(1) if d >= 16 else np.zeros(n))
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1]
    best = np.zeros(n)
    for s in range(8, d - 7):
        best = np.maximum(best, np.abs(cs[:, s - 1] / s - (tot - cs[:, s - 1]) / (d - s)))
    F.append(best)
    a, b = x[:, :-1], x[:, 1:]
    ca = a - a.mean(1, keepdims=True)
    cb = b - b.mean(1, keepdims=True)
    den = np.sqrt((ca * ca).sum(1) * (cb * cb).sum(1))
    F.append(np.where(den > 0, (ca * cb).sum(1) / np.maximum(den, 1e-300), 0.0))
    return np.stack(F, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    d = X.shape[1]
    Z = features(X)
    nf = Z.shape[1]
    mu = Z.mean(0)
    sd = Z.std(0)
    sd[sd < 1e-12] = 1.0
    Zs = (Z - mu) / sd
    A = np.concatenate([Zs, np.ones((len(Zs), 1))], axis=1)
    k = A.shape[1]
    w = np.zeros(k)
    reg = np.eye(k) * LAM
    reg[-1, -1] = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-np.clip(A @ w, -500, 500)))
        g = A.T @ (y - p) - reg @ w
        H = A.T @ (A * (p * (1 - p))[:, None]) + reg
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        w = w + step
    fmean = np.concatenate([mu, [0.0]])
    fstd = np.concatenate([sd, [1.0]])
    out = struct.pack("<3i", MAGIC, d, k)
    out += fmean.astype("<f8").tobytes() + fstd.astype("<f8").tobytes() + w.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N — logistic on hand-crafted anomaly features.
 * Weights: int32 magic 0x31464F41, d, k; float64 fmean[k], fstd[k], w[k] (last weight = bias).
 * Feature definitions mirror train.py exactly (double precision). Output: one byte, 1 if p>0.5. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x31464F41

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

#define NF 21

static void compute_features(const unsigned char *B, int d, double *F) {
    double *x = malloc(sizeof(double) * d);
    for (int i = 0; i < d; i++) x[i] = B[i] * (8.0 / 255.0) - 4.0;
    double mean = 0, mn = x[0], mx = x[0];
    int c0 = 0, c255 = 0;
    for (int i = 0; i < d; i++) { mean += x[i]; if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i];
        if (B[i] == 0) c0++; if (B[i] == 255) c255++; }
    mean /= d;
    double var = 0;
    for (int i = 0; i < d; i++) { double t = x[i] - mean; var += t * t; }
    double std = sqrt(var / d);
    double mfd = 0, xfd = 0, msd2 = 0, xsd2 = 0;
    for (int i = 0; i + 1 < d; i++) { double a = fabs(x[i + 1] - x[i]); mfd += a; if (a > xfd) xfd = a; }
    mfd /= (d - 1);
    for (int i = 2; i < d; i++) {
        double a = fabs(x[i] - 2.0 * x[i - 1] + x[i - 2]);
        msd2 += a; if (a > xsd2) xsd2 = a;
    }
    msd2 /= (d - 2);
    double sp4, sp2, sp34;
    {
        int s = d / 4; double l = 0, r = 0;
        for (int i = 0; i < s; i++) l += x[i];
        for (int i = s; i < d; i++) r += x[i];
        sp4 = fabs(r / (d - s) - l / s);
        s = d / 2; l = 0; r = 0;
        for (int i = 0; i < s; i++) l += x[i];
        for (int i = s; i < d; i++) r += x[i];
        sp2 = fabs(r / (d - s) - l / s);
        s = 3 * d / 4; l = 0; r = 0;
        for (int i = 0; i < s; i++) l += x[i];
        for (int i = s; i < d; i++) r += x[i];
        sp34 = fabs(r / (d - s) - l / s);
    }
    int zc = 0, zcA = 0, zcB = 0;
    for (int i = 0; i + 1 < d; i++)
        if ((x[i] - mean) * (x[i + 1] - mean) < 0) zc++;
    int h = d / 2;
    for (int i = 0; i + 1 < h; i++) if ((x[i] - mean) * (x[i + 1] - mean) < 0) zcA++;
    for (int i = h; i + 1 < d; i++) if ((x[i] - mean) * (x[i + 1] - mean) < 0) zcB++;
    double maxe = 0, meane = 0;
    int ce = 0;
    for (int i = 0; i < d; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 3 > d ? d : i + 3;
        double s = 0;
        for (int j = lo; j < hi; j++) s += x[j];
        double e = fabs(x[i] - s / (hi - lo));
        meane += e; if (e > maxe) maxe = e; if (e > 2.0) ce++;
    }
    meane /= d;
    double trend = 0;
    if (d >= 16) {
        double l = 0, r = 0;
        for (int i = 0; i < 8; i++) l += x[i];
        for (int i = d - 8; i < d; i++) r += x[i];
        trend = r / 8.0 - l / 8.0;
    }
    double maxsplit = 0, tot = 0;
    for (int i = 0; i < d; i++) tot += x[i];
    double pre = 0;
    for (int s = 8; s <= d - 8; s++) {
        pre += x[s - 1];
        double v = fabs(pre / s - (tot - pre) / (d - s));
        if (v > maxsplit) maxsplit = v;
    }
    double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    for (int i = 0; i + 1 < d; i++) { sa += x[i]; sb += x[i + 1]; }
    sa /= d - 1; sb /= d - 1;
    for (int i = 0; i + 1 < d; i++) {
        double a = x[i] - sa, b = x[i + 1] - sb;
        saa += a * a; sbb += b * b; sab += a * b;
    }
    double den = sqrt(saa * sbb);
    double r1 = den > 0 ? sab / den : 0.0;
    int i = 0;
    F[i++] = mean; F[i++] = std; F[i++] = mn; F[i++] = mx;
    F[i++] = (double)c0; F[i++] = (double)c255;
    F[i++] = mfd; F[i++] = xfd; F[i++] = msd2; F[i++] = xsd2;
    F[i++] = sp4; F[i++] = sp2; F[i++] = sp34;
    F[i++] = (double)zc; F[i++] = (double)(zcA > zcB ? zcA - zcB : zcB - zcA);
    F[i++] = maxe; F[i++] = meane; F[i++] = (double)ce;
    F[i++] = trend; F[i++] = maxsplit; F[i++] = r1;
    free(x);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, k;
    memcpy(&d, wb + 4, 4); memcpy(&k, wb + 8, 4);
    if (d < 1 || k != NF || nw != 12 + 24L * k) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *fmean = (const double *)(wb + 12);
    const double *fstd = fmean + k;
    const double *w = fstd + k;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *F = malloc(sizeof(double) * NF);
    for (long i = 0; i < N; i++) {
        uint32_t rk; const unsigned char *xi = next_rec(x, nx, &pos, &rk);
        if ((int)rk != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rk, d); return 3; }
        compute_features(xi, d, F);
        double z = w[NF - 1];
        for (int j = 0; j + 1 < NF; j++) {
            double s = fstd[j] < 1e-12 ? 1.0 : fstd[j];
            z += w[j] * ((F[j] - fmean[j]) / s);
        }
        double p = 0.5 * (1.0 + tanh(0.5 * z)); /* sigmoid(z) */
        unsigned char out = p > 0.5 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```