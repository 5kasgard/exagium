```hypothesis
Family: feat-cusum — a two-class sparse linear model over handcrafted anomaly-detection features of the 64-byte window: per-sample second-difference residuals (spikes), first differences (frequency change), centered cumulative sums (level shifts), plus ~10 pooled statistics (max/mean residual, CUSUM peak, half-mean gap, smoothness gap, lag-1 autocorr, range). All features z-scored on train; weighted logistic regression (full-batch Adam, deterministic, no RNG); decision bias tuned on the card's tuning split (last 20% of train.in). Prior anofeat-style feature models reached 0.98+ at low cost; a CUSUM residual basis targets exactly the three injected anomaly types, so it should beat label-linear (0.9595) at similar or lower cost. Failure mode: if the injections are shaped differently than assumed, accuracy will stall near the majority floor (0.895) or below label-linear, showing the feature basis misses the anomaly geometry.
```
```python
"""feat-cusum: sparse linear anomaly detector over handcrafted residual/CUSUM features.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features (201): 64 second-difference residuals r_t, 63 first differences d_t, 64 centered
cumulative sums c_t/64, 10 pooled stats. Z-scored; weighted logistic regression, full-batch
Adam 3000 steps; bias offset tuned on the tuning split (last 20% of train.in, file order).
Weights: int32 magic 0x31464101, F, C; float32 mean[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x31464101
F = 201
STEPS, LR, LAM = 3000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    r = np.empty((n, 64))
    r[:, 0] = x[:, 1] - x[:, 0]
    r[:, -1] = x[:, -1] - x[:, -2]
    r[:, 1:-1] = x[:, 1:-1] - 0.5 * (x[:, :-2] + x[:, 2:])
    d = np.diff(x, axis=1)
    mu = x.mean(axis=1, keepdims=True)
    c = np.cumsum(x - mu, axis=1) / 64.0
    feats = [r, d, c]
    mxr = np.abs(r).max(1)
    mnr = np.abs(r).mean(1)
    sdr = r.std(1)
    sxx = x.std(1) + 1e-6
    mxc = np.abs(c).max(1) / sxx
    hd = x[:, 32:].mean(1) - x[:, :32].mean(1)
    mxd = np.abs(d).max(1)
    sdd = d.std(1)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(x, axis=1)], axis=1)
    t = np.arange(64)
    lo = np.maximum(0, t - 2)
    hi = np.minimum(63, t + 2)
    m = (cs[:, hi + 1] - cs[:, lo]) / (hi - lo + 1)
    m2 = np.abs(x - m).mean(1)
    var = x.var(1) + 1e-12
    ac = ((x[:, 1:] - mu) * (x[:, :-1] - mu)).sum(1) / 63.0 / var
    rng = x.max(1) - x.min(1)
    return np.column_stack(feats + [s.reshape(-1, 1) for s in
                                    (mxr, mnr, sdr, mxc, hd, mxd, sdd, m2, ac, rng)])


def main():
    json.load(open(sys.argv[1]))
    recs_in = records(sys.argv[2])
    X = np.frombuffer(b"".join(recs_in), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    Fv = features(X)
    mean = Fv.mean(0)
    sd = Fv.std(0)
    sd[sd == 0] = 1.0
    Z = ((Fv - mean) / sd).astype(np.float64)
    n = len(y)
    n1 = int((y == 1).sum())
    n0 = n - n1
    sw = np.where(y == 1, n / (2.0 * max(n1, 1)), n / (2.0 * max(n0, 1)))
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((F, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        s = Z @ W + b
        s = s - s.max(1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(1, keepdims=True)
        g = (p - Y) * sw[:, None] / n
        gW = Z.T @ g + LAM * W
        gb = g.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    ntune = n - (4 * n) // 5
    Zt = Z[n - ntune:]
    yt = y[n - ntune:]
    off, best = 0.0, -1.0
    for o in np.linspace(-1.5, 1.5, 61):
        pred = (Zt @ W[:, 1] + b[1] + o) > (Zt @ W[:, 0] + b[0])
        acc = float((pred.astype(np.int64) == yt).mean())
        if acc > best:
            best, off = acc, float(o)
    b[1] += off
    out = struct.pack("<3i", MAGIC, F, C)
    out += mean.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* feat-cusum infer: ./infer weights.bin in.rec N
 * Recomputes the 201 handcrafted features per 64-byte record, z-scores, argmax over 2 classes.
 * Weights: int32 magic 0x31464101, F, C; float32 mean[F], sd[F], W[F][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 201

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

static void feat(const unsigned char *bb, double *f) {
    double x[64], cs[65], mean = 0.0, var = 0.0;
    for (int t = 0; t < 64; t++) { x[t] = bb[t] * (8.0 / 255.0) - 4.0; mean += x[t]; }
    mean /= 64.0;
    for (int t = 0; t < 64; t++) var += (x[t] - mean) * (x[t] - mean);
    var /= 64.0;
    double sd = sqrt(var);
    f[0] = x[1] - x[0];
    f[63] = x[63] - x[62];
    for (int t = 1; t < 63; t++) f[t] = x[t] - 0.5 * (x[t - 1] + x[t + 1]);
    double run = 0.0;
    for (int t = 0; t < 63; t++) { f[64 + t] = x[t + 1] - x[t]; run += x[t] - mean; f[127 + t] = run / 64.0; }
    run += x[63] - mean; f[190] = run / 64.0;
    double mxr = 0.0, mnr = 0.0, sr = 0.0, mxc = 0.0, hd = 0.0, mxd = 0.0, sdd = 0.0, m2 = 0.0, num = 0.0, mn = x[0], mx = x[0];
    for (int t = 0; t < 64; t++) {
        double a = fabs(f[t]); if (a > mxr) mxr = a; mnr += a; sr += f[t] * f[t];
        if (fabs(f[127 + t]) > mxc) mxc = fabs(f[127 + t]);
        if (x[t] < mn) mn = x[t]; if (x[t] > mx) mx = x[t];
    }
    mnr /= 64.0; sr = sqrt(sr / 64.0);
    for (int t = 0; t < 63; t++) {
        double a = fabs(f[64 + t]); if (a > mxd) mxd = a; sdd += f[64 + t] * f[64 + t];
        num += (x[t] - mean) * (x[t + 1] - mean);
    }
    sdd = sqrt(sdd / 63.0);
    hd = 0.0;
    for (int t = 32; t < 64; t++) hd += x[t];
    for (int t = 0; t < 32; t++) hd -= x[t];
    hd /= 32.0;
    cs[0] = 0.0;
    for (int t = 0; t < 64; t++) cs[t + 1] = cs[t] + x[t];
    for (int t = 0; t < 64; t++) {
        int lo = t - 2 < 0 ? 0 : t - 2, hi = t + 2 > 63 ? 63 : t + 2;
        m2 += fabs(x[t] - (cs[hi + 1] - cs[lo]) / (hi - lo + 1));
    }
    m2 /= 64.0;
    f[191] = mxr; f[192] = mnr; f[193] = sr; f[194] = mxc / (sd + 1e-6);
    f[195] = hd; f[196] = mxd; f[197] = sdd; f[198] = m2;
    f[199] = num / 63.0 / (var + 1e-12); f[200] = mx - mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x31464101) { fprintf(stderr, "bad weights\n"); return 3; }
    int f = hd[1], C = hd[2];
    if (f != F || C != 2 || nw != 12L + 4L * (4L * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 3), *sdf = mean + F, *W = sdf + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[F];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feat(xi, fv);
        double sc[2] = {b[0], b[1]};
        for (int j = 0; j < F; j++) {
            double z = (fv[j] - (double)mean[j]) / ((double)sdf[j] + 1e-6);
            sc[0] += z * (double)W[j];
            sc[1] += z * (double)W[F + j];
        }
        unsigned char best = sc[1] > sc[0] ? 1 : 0;
        unsigned char rec[1] = {best};
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```