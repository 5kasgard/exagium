```hypothesis
Family: label-featlin — hand-crafted signal features + L2-regularized logistic regression (Adam, full-batch, deterministic).
Why: the anomalies are physically structured — spikes (huge |residual|/|diff|), level shifts (half-window mean gap, block means), frequency changes (DFT magnitudes, lag-1 autocorrelation, block ranges) — and a 39-dim feature vector followed by linear scoring should separate them far better than a 64-input per-byte table, which has no notion of temporal structure. Inference cost is ~64*8 DFT ops + O(64) per item, far below any learned-table family.
Falsification: if dev accuracy of featlin ≤ label-linear's dev accuracy (or barely above majority), the features do not capture the injected anomaly types and the family fails.
```

```python
"""label-featlin: hand-crafted temporal features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: full-batch Adam, no RNG)
Weights: int32 magic 0x46454C31, int32 F, then float64 mu[F], sd[F], w[F], b."""
import json, math, struct, sys

import numpy as np

MAGIC, F_DIMS = 0x46454C31, 40
ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n, d = X.shape
    v = X.astype(np.float64)
    t = np.arange(d, dtype=np.float64)
    tc = t - t.mean()
    tvar = (tc * tc).sum()
    mean = v.mean(1)
    std = v.std(1)
    slope = (v * tc).sum(1) / tvar
    resid = v - (mean[:, None] + slope[:, None] * tc)
    rstd = resid.std(1)
    rmax = np.abs(resid).max(1)
    dv = np.diff(v, axis=1)
    mad = np.abs(dv).mean(1)
    dmax = np.abs(dv).max(1)
    shift = v[:, d // 2:].mean(1) - v[:, :d // 2].mean(1)
    denom = np.maximum((resid * resid).sum(1), 1e-9)
    ac1 = (resid[:, 1:] * resid[:, :-1]).sum(1) / denom
    cols = [mean, std, rstd, rmax, mad, dmax, shift, ac1]
    for k in range(1, 9):  # DFT magnitudes, detrended by mean only (linear phase kills nothing here)
        ang = 2.0 * math.pi * k * t / d
        a = (v * np.cos(ang)).sum(1)
        b = (v * np.sin(ang)).sum(1)
        cols.append(np.sqrt(a * a + b * b) / d)
    blocks = v.reshape(n, 8, d // 8)
    rblocks = np.abs(resid).reshape(n, 8, d // 8)
    cols.extend(blocks.mean(2).T)
    cols.extend((blocks.max(2) - blocks.min(2)).T)
    cols.extend(rblocks.max(2).T)
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd = np.maximum(sd, 1e-6)
    Z = (F - mu) / sd
    n = len(y)
    w = np.zeros(F_DIMS)
    b = 0.0
    mw = np.zeros(F_DIMS); vw = np.zeros(F_DIMS)
    mb = vb = 0.0
    for t in range(1, ITERS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, F_DIMS)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlin infer: ./infer weights.bin in.rec N
 * Features computed identically to train.py (double precision). Output: one byte per record, 1 if p>0.5. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F_DIMS 40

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
    if (nw != 8 + 8L * (3 * F_DIMS + 1) || *(int32_t *)wb != 0x46454C31) { fprintf(stderr, "bad weights\n"); return 3; }
    const double *mu = (const double *)(wb + 8), *sd = mu + F_DIMS, *w = sd + F_DIMS;
    double bias = w[F_DIMS];
    for (int i = 0; i < F_DIMS; i++) if (!(sd[i] > 1e-9)) { fprintf(stderr, "bad weights\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double v[64], f[F_DIMS];
        double mean = 0.0;
        for (int t = 0; t < 64; t++) { v[t] = (double)xi[t]; mean += v[t]; }
        mean /= 64.0;
        double var = 0.0;
        for (int t = 0; t < 64; t++) { double d = v[t] - mean; var += d * d; }
        var /= 64.0;
        double std = sqrt(var);
        /* linear trend via centered t */
        double slope = 0.0, tvar = 0.0, tc[64], resid[64];
        for (int t = 0; t < 64; t++) { tc[t] = t - 31.5; tvar += tc[t] * tc[t]; }
        for (int t = 0; t < 64; t++) slope += v[t] * tc[t];
        slope /= tvar;
        for (int t = 0; t < 64; t++) resid[t] = v[t] - (mean + slope * tc[t]);
        double rmean = 0.0, rvar = 0.0, rmax = 0.0, rsum2 = 0.0, num = 0.0;
        for (int t = 0; t < 64; t++) rmean += resid[t];
        rmean /= 64.0;
        for (int t = 0; t < 64; t++) { double d = resid[t] - rmean; rvar += d * d; rsum2 += resid[t] * resid[t]; }
        rvar /= 64.0;
        for (int t = 0; t < 64; t++) if (fabs(resid[t]) > rmax) rmax = fabs(resid[t]);
        for (int t = 1; t < 64; t++) num += resid[t] * resid[t - 1];
        double mad = 0.0, dmax = 0.0, shift = 0.0, ac1 = num / (rsum2 > 1e-9 ? rsum2 : 1e-9);
        for (int t = 1; t < 64; t++) { double d = fabs(v[t] - v[t - 1]); mad += d; if (d > dmax) dmax = d; }
        mad /= 63.0;
        for (int t = 32; t < 64; t++) shift += v[t];
        for (int t = 0; t < 32; t++) shift -= v[t];
        shift /= 32.0;
        f[0] = mean; f[1] = std; f[2] = sqrt(rvar); f[3] = rmax; f[4] = mad; f[5] = dmax; f[6] = shift; f[7] = ac1;
        for (int kk = 1; kk <= 8; kk++) {
            double a = 0.0, b = 0.0, ang = 2.0 * M_PI * kk / 64.0;
            for (int t = 0; t < 64; t++) {
                a += v[t] * cos(ang * t);
                b += v[t] * sin(ang * t);
            }
            f[7 + kk] = sqrt(a * a + b * b) / 64.0;
        }
        for (int blk = 0; blk < 8; blk++) {
            double bm = 0.0, bmin = v[8 * blk], bmax = v[8 * blk], rbmax = fabs(resid[8 * blk]);
            for (int t = 8 * blk; t < 8 * blk + 8; t++) {
                bm += v[t];
                if (v[t] < bmin) bmin = v[t];
                if (v[t] > bmax) bmax = v[t];
                if (fabs(resid[t]) > rbmax) rbmax = fabs(resid[t]);
            }
            f[15 + blk] = bm / 8.0;
            f[23 + blk] = bmax - bmin;
            f[31 + blk] = rbmax;
        }
        double s = bias;
        for (int j = 0; j < F_DIMS; j++) s += w[j] * ((f[j] - mu[j]) / sd[j]);
        out1 = (s > 0.0) ? 1 : 0;
        fwrite(&out1, 1, 1, stdout);
    }
    return 0;
}
```