```hypothesis
Family: label-arresid — a robust autoregressive-style residual statistic model. Instead of learning per-byte
tables (label-linear) or raw-feature MLPs, I compute 19 deterministic robust statistics per window: max/mean/energy
and tail counts of first and second differences normalized by their median absolute deviation, a running
changepoint (level-shift) statistic, kurtosis, range, diff lag-1 autocorrelation, half-window energy asymmetry,
and linear slope. These map directly onto the three injected anomaly types: +-8sd spikes blow up max|d|,
kurtosis and tail counts; +6sd level shifts blow up the changepoint and slope statistics; frequency changes
raise diff/second-diff energy, autocorrelation and half-window asymmetry. A single L2-regularized logistic
layer over the standardized statistics is trained deterministically in closed-ish full-batch GD.
Expected: well above label-linear's 0.9595, near the engineered-feature front, at a few thousand
instructions per item (all features are O(64) scans plus one O(64) changepoint pass). If dev accuracy does not
clear 0.96, the robust statistics do not separate the anomaly types and the family fails.
```

```python
"""label-arresid: robust residual/statistic features + logistic for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Weights: int32 magic 0x31525241, int32 F(=19); float32 mu[F], sd[F], w[F], bias."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, ITERS = 1, 0.5, 1e-3, 10000
MAGIC, F = 0x31525241, 19


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Y):
    n = len(Y)
    m = Y.mean(1)
    sd = np.maximum(Y.std(1), 1e-9)
    Yc = Y - m[:, None]
    d = np.diff(Y, axis=1)                      # (n,63)
    dd = np.diff(Y, 2, axis=1)                  # (n,62)
    ad, aadd = np.abs(d), np.abs(dd)
    sdd = np.maximum(1.4826 * np.median(ad, axis=1), 1e-9)
    sddd = np.maximum(1.4826 * np.median(aadd, axis=1), 1e-9)
    ed = (d * d).mean(1)
    edd = (dd * dd).mean(1)
    f = []
    f.append(ad.max(1) / sdd)                                   # 0 spike
    f.append(ad.mean(1) / sdd)                                  # 1
    f.append(ed / (sdd * sdd))                                  # 2 diff energy
    f.append((ad > 4 * sdd[:, None]).sum(1).astype(np.float64))  # 3
    f.append((ad > 6 * sdd[:, None]).sum(1).astype(np.float64))  # 4
    f.append(np.abs(Yc).max(1) / sd)                            # 5
    cs = np.cumsum(Y, axis=1)
    tot = cs[:, -1:]
    ts = np.arange(1, 64, dtype=np.float64)
    left = cs[:, :63] / ts
    right = (tot - cs[:, :63]) / (64.0 - ts)
    den = sd[:, None] * np.sqrt(1.0 / ts + 1.0 / (64.0 - ts))
    f.append((np.abs(right - left) / den).max(1))               # 6 level shift
    f.append(edd / (sddd * sddd))                               # 7 2nd-diff energy
    f.append(aadd.max(1) / sddd)                                # 8
    f.append((aadd > 4 * sddd[:, None]).sum(1).astype(np.float64))  # 9
    f.append(((Yc / sd[:, None]) ** 4).mean(1))                 # 10 kurtosis
    f.append((Y.max(1) - Y.min(1)) / sd)                        # 11 range
    f.append((d[:, :-1] * d[:, 1:]).mean(1) / (ed + 1e-9))      # 12 diff autocorr
    f.append(np.log1p(ed / (sdd * sdd)))                        # 13
    f.append(np.log1p(((Yc / sd[:, None]) ** 4).mean(1)))       # 14
    e1 = (d[:, :32] ** 2).mean(1)
    e2 = (d[:, 32:] ** 2).mean(1)
    f.append(np.abs(e1 - e2) / (ed + 1e-9))                     # 15 half asymmetry
    i = np.arange(64.0) - 31.5
    f.append((Yc * i).sum(1) / 21840.0 / sd)                    # 16 slope
    d1 = (dd[:, :31] ** 2).mean(1)
    d2 = (dd[:, 31:] ** 2).mean(1)
    f.append(np.abs(d1 - d2) / (edd + 1e-9))                    # 17 2nd-diff asym
    f.append(sd)                                                # 18
    X = np.stack(f, axis=1)
    assert X.shape == (n, F)
    return X


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    P = feats(X)
    mu = P.mean(0)
    sg = np.maximum(P.std(0), 1e-9)
    Z = (P - mu) / sg
    w = np.zeros(F)
    b = 0.0
    for _ in range(ITERS):
        z = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        g = p - y
        gw = Z.T @ g / len(y) + L2 * w
        gb = g.mean()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<2i", MAGIC, F)
    out += mu.astype("<f4").tobytes() + sg.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-arresid inference: ./infer weights.bin in.rec N
 * Recomputes the 19 robust statistics per 64-byte window in double and thresholds a
 * standardized linear score. Weights: int32 magic 0x31525241, int32 F(=19);
 * float32 mu[F], sd[F], w[F], bias. Output record: one byte, the class. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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

static double median_n(double *a, int n) { /* insertion sort; matches np.median */
    for (int i = 1; i < n; i++) {
        double v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4);
    if (magic != 0x31525241 || F != 19 || nw != 12 + 12L * F) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sg = mu + F, *w = sg + F;
    float bf; memcpy(&bf, w + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double y[64], m = 0.0, v = 0.0, sd, sdd, sddd;
        double d[63], ad[63], dd[62], aadd[62], fe[19];
        for (int j = 0; j < 64; j++) { y[j] = (double)xi[j]; m += y[j]; }
        m /= 64.0;
        for (int j = 0; j < 64; j++) { double q = y[j] - m; v += q * q; }
        v /= 64.0; sd = sqrt(v); if (sd < 1e-9) sd = 1e-9;
        for (int j = 0; j < 63; j++) { d[j] = y[j + 1] - y[j]; ad[j] = fabs(d[j]); }
        for (int j = 0; j < 62; j++) { dd[j] = y[j + 2] - 2.0 * y[j + 1] + y[j]; aadd[j] = fabs(dd[j]); }
        sdd = 1.4826 * median_n(ad, 63); if (sdd < 1e-9) sdd = 1e-9;
        sddd = 1.4826 * median_n(aadd, 62); if (sddd < 1e-9) sddd = 1e-9;
        double ed = 0, mad = 0, maxad = 0, c4 = 0, c6 = 0;
        for (int j = 0; j < 63; j++) {
            ed += d[j] * d[j]; mad += ad[j];
            if (ad[j] > maxad) maxad = ad[j];
            if (ad[j] > 4.0 * sdd) c4++;
            if (ad[j] > 6.0 * sdd) c6++;
        }
        ed /= 63.0; mad /= 63.0;
        double edd = 0, maxdd = 0, cdd = 0;
        for (int j = 0; j < 62; j++) {
            edd += dd[j] * dd[j];
            if (aadd[j] > maxdd) maxdd = aadd[j];
            if (aadd[j] > 4.0 * sddd) cdd++;
        }
        edd /= 62.0;
        double maxdy = 0, s4 = 0, ymin = y[0], ymax = y[0];
        for (int j = 0; j < 64; j++) {
            double q = fabs(y[j] - m); if (q > maxdy) maxdy = q;
            double z = (y[j] - m) / sd; s4 += z * z * z * z;
            if (y[j] < ymin) ymin = y[j]; if (y[j] > ymax) ymax = y[j];
        }
        s4 /= 64.0;
        double tot = m * 64.0, cs = 0.0, best = 0.0;
        for (int t = 1; t < 64; t++) {
            cs += y[t - 1];
            double left = cs / (double)t, right = (tot - cs) / (double)(64 - t);
            double den = sd * sqrt(1.0 / (double)t + 1.0 / (double)(64 - t));
            double st = fabs(right - left) / den;
            if (st > best) best = st;
        }
        double acd = 0.0;
        for (int j = 0; j < 62; j++) acd += d[j] * d[j + 1];
        acd /= 62.0; acd /= (ed + 1e-9);
        double e1 = 0, e2 = 0;
        for (int j = 0; j < 32; j++) e1 += d[j] * d[j];
        for (int j = 32; j < 63; j++) e2 += d[j] * d[j];
        e1 /= 32.0; e2 /= 31.0;
        double num = 0.0;
        for (int j = 0; j < 64; j++) num += (y[j] - m) * ((double)j - 31.5);
        double dd1 = 0, dd2 = 0;
        for (int j = 0; j < 31; j++) dd1 += dd[j] * dd[j];
        for (int j = 31; j < 62; j++) dd2 += dd[j] * dd[j];
        dd1 /= 31.0; dd2 /= 31.0;
        fe[0] = maxad / sdd;
        fe[1] = mad / sdd;
        fe[2] = ed / (sdd * sdd);
        fe[3] = c4;
        fe[4] = c6;
        fe[5] = maxdy / sd;
        fe[6] = best;
        fe[7] = edd / (sddd * sddd);
        fe[8] = maxdd / sddd;
        fe[9] = cdd;
        fe[10] = s4;
        fe[11] = (ymax - ymin) / sd;
        fe[12] = acd;
        fe[13] = log1p(fe[2]);
        fe[14] = log1p(s4);
        fe[15] = fabs(e1 - e2) / (ed + 1e-9);
        fe[16] = num / 21840.0 / sd;
        fe[17] = fabs(dd1 - dd2) / (edd + 1e-9);
        fe[18] = sd;
        double score = (double)bf;
        for (int j = 0; j < F; j++)
            score += (double)w[j] * ((fe[j] - (double)mu[j]) / (double)sg[j]);
        unsigned char out = score > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```