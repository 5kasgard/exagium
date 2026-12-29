```hypothesis
Family: label-statlog (handcrafted time-series anomaly statistics + logistic head, MAGIC "LST1").
Why: the three anomaly types (spike, level shift, frequency change) are each captured almost
linearly by simple statistics — max |median-removed residual| and top-k residuals (spike),
multi-split half-mean differences (level shift), per-segment zero-crossing rate and segment-std
dispersion (frequency change) — while plain label-linear must learn them from raw byte tables
with no notion of time order. A ~20-feature z-scored logistic model should separate the classes
far better than a per-byte linear table, at a fraction of the inference cost (one pass, ~64
float ops + 20-d dot product, no 64x256 table lookups).
Fail signal: if dev accuracy of statlog does not exceed the label-linear table family (or its
per-item cost is not lower), the handcrafted features are missing the anomalies' shape and the
family should be dropped.
```

```python
"""label-statlog: handcrafted window statistics + z-scored logistic head for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: full-batch Adam, fixed steps, single thread)
Features (float64, computed identically in infer.c): detrended-residual std, median-removed
residual max and top-5 mean (spike), half-mean differences at splits 32/16/48 (level shift),
|second-difference| max and top-3 mean, first-difference std and mean-abs (spike), per-16-sample
zero-crossing max/min/range/std and per-segment std max/min/std (frequency change), high-frequency
residual max/energy. Weights: int32 magic 0x54535431, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x54535431
LR, STEPS, L2 = 0.05, 600, 1e-4


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    n, d = V.shape
    t = np.arange(d, dtype=np.float64)
    tc = t - t.mean()
    tss = float((tc * tc).sum())
    mean = V.mean(1)
    slope = (V * tc).sum(1) / tss
    r = V - mean[:, None] - slope[:, None] * tc
    med = np.median(r, 1, keepdims=True)
    a = np.abs(r - med)
    asort = np.sort(a, 1)
    d1 = np.diff(V, axis=1)
    ad1 = np.abs(d1)
    ad2 = np.abs(np.diff(V, 2, axis=1))
    sm = (V[:, :-2] + V[:, 1:-1] + V[:, 2:]) / 3.0
    hf = V[:, 1:-1] - sm
    rr = r.reshape(n, 4, 16)
    zc = np.zeros((n, 4))
    sstd = np.zeros((n, 4))
    for s in range(4):
        zc[:, s] = ((rr[:, s, 1:] * rr[:, s, :-1]) < 0).sum(1)
        sstd[:, s] = rr[:, s].std(1)
    cols = [r.std(1), a.max(1), asort[:, -5:].mean(1),
            np.abs(V[:, :32].mean(1) - V[:, 32:].mean(1))]
    for s in (16, 32, 48):
        cols.append(np.abs(V[:, :s].mean(1) - V[:, s:].mean(1)))
    cols += [ad2.max(1), np.sort(ad2, 1)[:, -3:].mean(1), d1.std(1), ad1.mean(1),
             zc.max(1), zc.min(1), zc.max(1) - zc.min(1), zc.std(1),
             sstd.max(1), sstd.min(1), sstd.std(1),
             np.abs(hf).max(1), (hf * hf).mean(1)]
    return np.stack(cols, 1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = feats(V)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    n = Z.shape[0]
    W = np.zeros((F.shape[1], C), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    idx = np.arange(n)
    oh = np.zeros((n, C), np.float64)
    oh[idx, y] = 1.0
    for t in range(1, STEPS + 1):
        s = Z @ W + b
        s = s - s.max(1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(1, keepdims=True)
        g = (p - oh) / n
        gW = Z.T @ g + L2 * W
        gb = g.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, F.shape[1], C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statlog: ./infer weights.bin in.rec N
 * Recomputes the same 20 window statistics as train.py (float64), z-scores them with the
 * stored mu/sd and applies a linear softmax head; writes one class byte per record.
 * Weights format: int32 magic 0x54535431, F, C; float32 mu[F], sd[F], W[F][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 64
#define MAGIC 0x54535431

static int cmpd(const void *pa, const void *pb) {
    double x = *(const double *)pa, y = *(const double *)pb;
    return x < y ? -1 : x > y ? 1 : 0;
}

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

static void feats(const unsigned char *b, int d, double *f) {
    double v[MAXF], r[MAXF], a[MAXF], tmp[MAXF], tc[MAXF];
    double mean = 0, sl = 0, tss = 0, med, rmean = 0, rstd = 0, amax = 0;
    for (int j = 0; j < d; j++) {
        v[j] = b[j] / 255.0 * 8.0 - 4.0;
        tc[j] = j - (d - 1) / 2.0;
        tss += tc[j] * tc[j];
        mean += v[j];
    }
    mean /= d;
    for (int j = 0; j < d; j++) sl += v[j] * tc[j];
    sl /= tss;
    for (int j = 0; j < d; j++) r[j] = v[j] - mean - sl * tc[j];
    memcpy(tmp, r, sizeof(double) * d);
    qsort(tmp, d, sizeof(double), cmpd);
    med = (tmp[d / 2 - 1] + tmp[d / 2]) / 2.0;
    for (int j = 0; j < d; j++) { a[j] = fabs(r[j] - med); if (a[j] > amax) amax = a[j]; rmean += r[j]; }
    rmean /= d;
    for (int j = 0; j < d; j++) rstd += (r[j] - rmean) * (r[j] - rmean);
    rstd = sqrt(rstd / d);
    /* top5 of |r - med| */
    memcpy(tmp, a, sizeof(double) * d);
    qsort(tmp, d, sizeof(double), cmpd);
    double top5 = 0;
    for (int j = d - 5; j < d; j++) top5 += tmp[j];
    top5 /= 5.0;
    /* half-mean differences at splits 32, 16, 48 (on raw v) */
    double sh[3];
    int splits[3] = {32, 16, 48};
    for (int s = 0; s < 3; s++) {
        int k = splits[s], m1 = 0, m2 = 0;
        for (int j = 0; j < k; j++) m1 += v[j];
        for (int j = k; j < d; j++) m2 += v[j];
        sh[s] = fabs(m1 / (double)k - m2 / (double)(d - k));
    }
    /* second differences */
    double ad2[MAXF]; int nd2 = d - 2;
    double amax2 = 0;
    for (int j = 0; j < nd2; j++) {
        ad2[j] = fabs(v[j + 2] - 2.0 * v[j + 1] + v[j]);
        if (ad2[j] > amax2) amax2 = ad2[j];
    }
    memcpy(tmp, ad2, sizeof(double) * nd2);
    qsort(tmp, nd2, sizeof(double), cmpd);
    double top3 = (tmp[nd2 - 1] + tmp[nd2 - 2] + tmp[nd2 - 3]) / 3.0;
    /* first differences */
    double d1m = 0, d1s = 0, d1a = 0;
    int nd1 = d - 1;
    double df[MAXF];
    for (int j = 0; j < nd1; j++) { df[j] = v[j + 1] - v[j]; d1m += df[j]; d1a += fabs(df[j]); }
    d1m /= nd1; d1a /= nd1;
    for (int j = 0; j < nd1; j++) d1s += (df[j] - d1m) * (df[j] - d1m);
    d1s = sqrt(d1s / nd1);
    /* per-16-sample zero crossings and std of detrended residual */
    double zc[4], sstd[4];
    for (int s = 0; s < 4; s++) {
        int cnt = 0; double m = 0, vv = 0;
        for (int j = s * 16; j < s * 16 + 16; j++) m += r[j];
        m /= 16.0;
        for (int j = s * 16; j < s * 16 + 16; j++) vv += (r[j] - m) * (r[j] - m);
        sstd[s] = sqrt(vv / 16.0);
        for (int j = s * 16; j < s * 16 + 15; j++) if (r[j] * r[j + 1] < 0) cnt++;
        zc[s] = cnt;
    }
    double zcm = zc[0], zcn = zc[0], zcmu = 0, zcvar = 0;
    double ssm = sstd[0], ssn = sstd[0], ssmu = 0, ssvar = 0;
    for (int s = 0; s < 4; s++) {
        if (zc[s] > zcm) zcm = zc[s];
        if (zc[s] < zcn) zcn = zc[s];
        if (sstd[s] > ssm) ssm = sstd[s];
        if (sstd[s] < ssn) ssn = sstd[s];
        zcmu += zc[s]; ssmu += sstd[s];
    }
    zcmu /= 4.0; ssmu /= 4.0;
    for (int s = 0; s < 4; s++) { zcvar += (zc[s] - zcmu) * (zc[s] - zcmu); ssvar += (sstd[s] - ssmu) * (sstd[s] - ssmu); }
    /* high-frequency residual after 3-point moving average */
    double hmax = 0, hen = 0;
    int nh = d - 2;
    for (int j = 0; j < nh; j++) {
        double h = v[j + 1] - (v[j] + v[j + 1] + v[j + 2]) / 3.0;
        if (fabs(h) > hmax) hmax = fabs(h);
        hen += h * h;
    }
    int i = 0;
    f[i++] = rstd;      f[i++] = amax;      f[i++] = top5;      f[i++] = sh[0];
    f[i++] = sh[1];     f[i++] = sh[2];     f[i++] = amax2;     f[i++] = top3;
    f[i++] = d1s;       f[i++] = d1a;       f[i++] = zcm;       f[i++] = zcn;
    f[i++] = zcm - zcn; f[i++] = sqrt(zcvar / 4.0);
    f[i++] = ssm;       f[i++] = ssn;       f[i++] = sqrt(ssvar / 4.0);
    f[i++] = hmax;      f[i++] = hen / nh;
}

static void put_rec(FILE *fp, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, fp);
    fwrite(r, 1, k, fp);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != MAGIC || F < 1 || F > MAXF || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *bias = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[MAXF];
    double sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        feats(xi, 64, fv);
        for (int c = 0; c < C; c++) {
            double s = bias[c];
            for (int j = 0; j < F; j++) {
                double z = (fv[j] - mu[j]) / (sd[j] != 0.0f ? sd[j] : 1.0f);
                s += z * W[(long)j * C + c];
            }
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(wb); free(x);
    return 0;
}
```