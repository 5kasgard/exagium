```hypothesis
Family: label-anostat — a compact logistic model over 18 hand-built robust statistical
features of the 64-sample window (median, std, max robust z, spike counts, max raw and
linear-trend residuals, max split-point level shift, lag-1 residual autocorrelation,
high-frequency energy ratios via first/second differences, longest excursion run,
moving-average residual stats). The three injected anomaly types (spike, level shift,
frequency change) each map directly onto a few of these features, so a linear head on
standardized features should separate the classes far better than a per-byte linear
table (label-linear must learn temporal structure from raw bytes). Training is
full-batch Adam on 4000 windows — trivially deterministic and fast. Inference is ~18
passes over 64 bytes plus an 18-dim dot product, well under 1000 instructions per item,
so it should sit far below the current accuracy-cost front (e.g. featlog 0.9705 @ 4433).
Failure signature: dev accuracy at or below label-linear, or a large train/dev gap
indicating the features do not capture the injected anomalies.
```

```python
"""label-anostat: robust statistical features + L2 logistic head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Weights: int32 magic 0x54534E41, F, C; float32 mu[F], sd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

SEED = 1
LR, L2, STEPS = 0.05, 1e-3, 4000


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    mean = x.mean(1)
    var = x.var(1)
    std = np.sqrt(var)
    med = np.median(x, 1)
    mad = np.median(np.abs(x - med[:, None]), 1)
    rsig = 1.4826 * mad
    rsig = np.where(rsig > 1e-9, rsig, np.where(std > 1e-9, std, 1.0))
    r = (x - med[:, None]) / rsig[:, None]
    f2 = np.abs(r).max(1)
    f3 = (np.abs(r) > 3.5).sum(1).astype(np.float64)
    dx = np.diff(x, 1)
    f4 = np.abs(dx).max(1)
    f5 = (np.abs(dx) > 4.0).sum(1).astype(np.float64)
    h = d // 2
    f6 = x[:, h:].mean(1) - x[:, :h].mean(1)
    cs = np.cumsum(x, 1)
    t = np.arange(1, d)
    left = cs[:, t - 1] / t
    right = (cs[:, -1:] - cs[:, t - 1]) / (d - t)
    f7 = np.abs(left - right).max(1)
    tv = np.arange(d) - (d - 1) / 2.0
    slope = (x @ tv) / (tv * tv).sum()
    rl = x - (mean[:, None] + slope[:, None] * tv[None, :])
    f8 = np.abs(rl).max(1)
    f9 = rl.std(1)
    f10 = (rl[:, :-1] * rl[:, 1:]).mean(1) / (rl.var(1) + 1e-12)
    d2 = np.diff(x, 2)
    f11 = d2.var(1) / (var + 1e-12)
    f12 = dx.var(1) / (var + 1e-12)
    big = np.abs(r) > 2.0
    f13 = np.empty(n)
    for i in range(n):
        cur = best = 0
        for j in range(d):
            if big[i, j]:
                cur += 1
            else:
                if cur > best:
                    best = cur
                cur = 0
        f13[i] = max(best, cur)
    f14 = x.max(1) - x.min(1)
    idx = np.arange(d)
    lo = np.clip(idx - 2, 0, d)
    hi = np.clip(idx + 3, 0, d)
    cs0 = np.concatenate([np.zeros((n, 1)), np.cumsum(x, 1)], 1)
    ma = (cs0[:, hi] - cs0[:, lo]) / (hi - lo).astype(np.float64)[None, :]
    mr = x - ma
    f15 = np.abs(mr).max(1)
    f16 = mr.std(1)
    f17 = (np.abs(d2) > 6.0).sum(1).astype(np.float64)
    return np.stack([med, std, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12,
                     f13, f14, f15, f16, f17], 1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (F - mu) / sd
    n = len(Z)
    rng = np.random.default_rng(SEED)
    w = rng.normal(0.0, 0.01, C * (F.shape[1])).reshape(C, F.shape[1])
    b = np.zeros(C)
    mw = np.zeros_like(w); vw = np.zeros_like(w)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y.astype(np.int64)]
    for t in range(1, STEPS + 1):
        P = Z @ w.T + b
        P = P - P.max(1, keepdims=True)
        P = np.exp(P)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gw = G.T @ Z + L2 * w
        gb = G.sum(0)
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    nf = F.shape[1]
    out = struct.pack("<3i", 0x54534E41, nf, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anostat inference: ./infer weights.bin in.rec N
 * Recomputes the 18 robust statistical features per record (same formulas as train.py),
 * standardizes, and takes the argmax class. Output: one byte per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 18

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

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median_of(double *a, int n) {
    qsort(a, n, sizeof(double), cmp_dbl);
    return n % 2 ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static void compute_features(const unsigned char *xb, int d, double *f) {
    double x[4096], tmp[4096], r[4096], rl[4096], mr[4096];
    if (d > 4096) d = 4096;
    for (int i = 0; i < d; i++) x[i] = (double)xb[i] * (8.0 / 255.0) - 4.0;
    double sum = 0; for (int i = 0; i < d; i++) sum += x[i];
    double mean = sum / d;
    double v = 0; for (int i = 0; i < d; i++) v += (x[i] - mean) * (x[i] - mean);
    double var = v / d, std = var > 0 ? var : 0.0; std = var > 0 ? sqrt(var) : 0.0;
    for (int i = 0; i < d; i++) tmp[i] = x[i];
    double med = median_of(tmp, d);
    for (int i = 0; i < d; i++) tmp[i] = x[i] - med > 0 ? x[i] - med : med - x[i];
    double mad = median_of(tmp, d);
    double rsig = 1.4826 * mad;
    if (rsig <= 1e-9) rsig = std > 1e-9 ? std : 1.0;
    double f2 = 0, f3 = 0, f13 = 0, cur = 0;
    for (int i = 0; i < d; i++) {
        r[i] = (x[i] - med) / rsig;
        double a = r[i] > 0 ? r[i] : -r[i];
        if (a > f2) f2 = a;
        if (a > 3.5) f3 += 1;
        if (a > 2.0) { cur += 1; if (cur > f13) f13 = cur; } else cur = 0;
    }
    double f4 = 0, f5 = 0;
    double d1sum = 0, d1sq = 0;
    for (int i = 0; i < d - 1; i++) {
        double dx = x[i + 1] - x[i];
        double a = dx > 0 ? dx : -dx;
        if (a > f4) f4 = a;
        if (a > 4.0) f5 += 1;
        d1sum += dx; d1sq += dx * dx;
    }
    int nd1 = d - 1 > 0 ? d - 1 : 1;
    double d1mean = d1sum / nd1;
    double d1var = d1sq / nd1 - d1mean * d1mean; if (d1var < 0) d1var = 0;
    int h = d / 2;
    double s1 = 0, s2 = 0;
    for (int i = 0; i < h; i++) s1 += x[i];
    for (int i = h; i < d; i++) s2 += x[i];
    double f6 = s2 / (d - h) - s1 / (h > 0 ? h : 1);
    double f7 = 0, cs = 0;
    for (int t = 1; t < d; t++) {
        cs += x[t - 1];
        double left = cs / t, right = (sum - cs) / (d - t);
        double a = left - right; if (a < 0) a = -a;
        if (a > f7) f7 = a;
    }
    double tc = (d - 1) / 2.0, denom = 0, xtv = 0;
    for (int i = 0; i < d; i++) { double t0 = i - tc; denom += t0 * t0; xtv += x[i] * t0; }
    double slope = xtv / denom;
    rlsum: ;
    double rlm = 0;
    for (int i = 0; i < d; i++) { rl[i] = x[i] - (mean + slope * (i - tc)); rlm += rl[i]; }
    rlm /= d;
    double rlv = 0, f8 = 0, pr = 0;
    for (int i = 0; i < d; i++) {
        double c = rl[i] - rlm; rlv += c * c;
        double a = c > 0 ? c : -c; if (a > f8) f8 = a;
        if (i < d - 1) pr += rl[i] * rl[i + 1];
    }
    double rlvar = rlv / d;
    double f9 = rlvar > 0 ? sqrt(rlvar) : 0.0;
    double f10 = pr / (nd1) / (rlvar + 1e-12);
    double d2sum = 0, d2sq = 0, f17 = 0;
    for (int i = 0; i < d - 2; i++) {
        double d2 = x[i + 2] - 2 * x[i + 1] + x[i];
        d2sum += d2; d2sq += d2 * d2;
        double a = d2 > 0 ? d2 : -d2;
        if (a > 6.0) f17 += 1;
    }
    int nd2 = d - 2 > 0 ? d - 2 : 1;
    double d2mean = d2sum / nd2;
    double d2var = d2sq / nd2 - d2mean * d2mean; if (d2var < 0) d2var = 0;
    double f11 = d2var / (var + 1e-12), f12 = d1var / (var + 1e-12);
    double f14 = x[0], f14b = x[0];
    for (int i = 1; i < d; i++) { if (x[i] > f14) f14 = x[i]; if (x[i] < f14b) f14b = x[i]; }
    double cs0[4097]; cs0[0] = 0;
    for (int i = 0; i < d; i++) cs0[i + 1] = cs0[i] + x[i];
    double f15 = 0, mrs = 0, mrsq = 0;
    for (int i = 0; i < d; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2;
        int hi = i + 3 > d ? d : i + 3;
        mr[i] = x[i] - (cs0[hi] - cs0[lo]) / (hi - lo);
        double a = mr[i] > 0 ? mr[i] : -mr[i];
        if (a > f15) f15 = a;
        mrs += mr[i]; mrsq += mr[i] * mr[i];
    }
    double mrm = mrs / d;
    double mrvar = mrsq / d - mrm * mrm; if (mrvar < 0) mrvar = 0;
    double f16 = mrvar > 0 ? sqrt(mrvar) : 0.0;
    f[0] = med; f[1] = std; f[2] = f2; f[3] = f3; f[4] = f4; f[5] = f5;
    f[6] = f6; f[7] = f7; f[8] = f8; f[9] = f9; f[10] = f10; f[11] = f11;
    f[12] = f12; f[13] = f13; f[14] = f14 - f14b; f[15] = f15; f[16] = f16; f[17] = f17;
    (void)0;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char hdr[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(hdr, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x41 || wb[1] != 0x4E || wb[2] != 0x53 || wb[3] != 0x54) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (F != NF || C < 1 || C > 256 ||
        nw != 12 + 4L * (2L * F + (long)C * (F + 1))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *B = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != NF * 0 + (long)k && k > 4096) { fprintf(stderr, "item too long\n"); return 3; }
        compute_features(xi, (int)k, f);
        for (int c = 0; c < C; c++) {
            double s = B[c];
            for (int j = 0; j < F; j++)
                s += (double)W[(long)c * F + j] * (f[j] - (double)mu[j]) / (double)sd[j];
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