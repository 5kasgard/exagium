```hypothesis
Family "label-anofeat": hand-crafted anomaly features + L2-regularized logistic regression (Newton). Instead of learning per-byte tables, we decode bytes back to samples and extract 10 deterministic diagnostics aimed at the three injected anomaly types: global/second-difference/first-difference spikes (z-scores), half-mean shift (level shift), residual-from-linear-trend peak, and first-vs-second-half changes in std, zero-crossing rate and high-frequency energy (frequency change). These map each anomaly mode to an explicit statistic, so a 10-parameter classifier should beat a 64-byte linear model that must discover them. Risk: if the injected anomalies are shaped differently than assumed (e.g. spread spikes), features miss them and accuracy falls to ~majority, which would show the hypothesis is wrong. Cost: ~10 simple passes over 64 bytes per item — far cheaper than any learned-table family.
```

```python
"""label-anofeat: hand-crafted anomaly features + logistic regression (Newton) for 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features (computed on v = x/255*8-4, mirrored exactly in infer.c):
 mean, std, max|v-mean|/sd, max|2nd diff|/sd, |mean2-mean1|/sd, sd2-sd1,
 zc2-zc1 (zero-crossings of v-mean per sample), max|trend resid|/sd_resid,
 max|1st diff|/sd, log(mean diff^2 half2 / half1 + eps)
Weights: magic 'ANO1', int32 nf, float64 mu[nf], inv[nf], w[nf], b."""
import json, struct, sys
import numpy as np

NF = 10
LAM = 1e-3
ITERS = 60


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(v):
    # v: float64 (n,64) decoded samples
    n = v.shape[0]
    mu = v.mean(axis=1, keepdims=True)
    sd = v.std(axis=1, keepdims=True) + 1e-6
    r = v - mu
    f0 = mu[:, 0]
    f1 = sd[:, 0] - 1e-6
    f2 = np.abs(r).max(axis=1) / sd[:, 0]
    d2 = np.abs(np.diff(v, 2, axis=1)).max(axis=1) / sd[:, 0]
    v1, v2 = v[:, :32], v[:, 32:]
    f4 = np.abs(v2.mean(axis=1) - v1.mean(axis=1)) / sd[:, 0]
    f5 = v2.std(axis=1) - v1.std(axis=1)
    zc1 = (np.diff(np.signbit(v1 - mu), axis=1).sum(axis=1)) / 32.0
    zc2 = (np.diff(np.signbit(v2 - mu), axis=1).sum(axis=1)) / 32.0
    f6 = zc2 - zc1
    t = np.linspace(-1.0, 1.0, 64)
    tc = t - t.mean()
    slope = (v * tc).sum(axis=1) / (tc * tc).sum()
    resid = v - (mu + slope[:, None] * tc)
    rsd = resid.std(axis=1) + 1e-6
    f7 = np.abs(resid).max(axis=1) / rsd
    d1 = np.abs(np.diff(v, axis=1)).max(axis=1) / sd[:, 0]
    e1 = np.mean(np.diff(v1, axis=1) ** 2, axis=1)
    e2 = np.mean(np.diff(v2, axis=1) ** 2, axis=1)
    f9 = np.log(e2 / (e1 + 1e-9) + 1e-9)
    return np.stack([f0, f1, f2, d2, f4, f5, f6, f7, d1, f9], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    v = raw.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = feats(v)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    inv = np.where(sd > 1e-9, 1.0 / np.where(sd > 1e-9, sd, 1.0), 0.0)
    Z = (F - mu) * inv
    Z = np.hstack([Z, np.ones((Z.shape[0], 1))])
    w = np.zeros(Z.shape[1])
    Xw = Z * w  # not used; Newton below
    lam = LAM
    reg = np.ones(Z.shape[1]); reg[-1] = 0.0
    for _ in range(ITERS):
        s = 1.0 / (1.0 + np.exp(-Z @ w))
        g = Z.T @ (s - y) + lam * reg * w
        h = s * (1 - s)
        H = (Z * h[:, None]).T @ Z + lam * np.diag(reg) + 1e-6 * np.eye(Z.shape[1])
        w = w - np.linalg.solve(H, g)
    out = b"ANO1" + struct.pack("<i", NF)
    out += mu.astype("<f8").tobytes() + inv.astype("<f8").tobytes()
    out += w[:-1].astype("<f8").tobytes() + np.array([w[-1]], "<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N  — one output byte (class) per input record.
 * Weights: magic 'ANO1', int32 nf; float64 mu[nf], inv[nf], w[nf], b. Features mirror train.py exactly. */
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
    uint32_t k = buf[*pos] | buf[*pos+1] << 8 | buf[*pos+2] << 16 | (uint32_t)buf[*pos+3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

#define NF 10

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    if (memcmp(wb, "ANO1", 4) != 0) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t nf; memcpy(&nf, wb + 4, 4);
    if (nf != NF) { fprintf(stderr, "bad weights nf\n"); return 3; }
    if (nw != (long)(8 + 4 * NF * sizeof(double))) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8);
    const double *inv = mu + NF;
    const double *w = inv + NF;
    double b = w[NF];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        double v[64], m = 0.0;
        for (int j = 0; j < 64; j++) { v[j] = xi[j] / 255.0 * 8.0 - 4.0; m += v[j]; }
        m /= 64.0;
        double sd = 0.0;
        for (int j = 0; j < 64; j++) sd += (v[j] - m) * (v[j] - m);
        sd = sqrt(sd / 64.0) + 1e-6;
        double m1 = 0.0, m2 = 0.0, s1 = 0.0, s2 = 0.0;
        for (int j = 0; j < 32; j++) { m1 += v[j]; m2 += v[j+32]; }
        m1 /= 32.0; m2 /= 32.0;
        for (int j = 0; j < 32; j++) { s1 += (v[j]-m1)*(v[j]-m1); s2 += (v[j+32]-m2)*(v[j+32]-m2); }
        s1 = sqrt(s1 / 32.0); s2 = sqrt(s2 / 32.0);
        double f2 = 0, d2m = 0, d1m = 0, f7 = 0;
        for (int j = 0; j < 64; j++) { double a = fabs(v[j] - m); if (a > f2) f2 = a; }
        f2 /= sd;
        for (int j = 0; j + 2 < 64; j++) {
            double a = fabs(v[j+2] - 2*v[j+1] + v[j]);
            if (a > d2m) d2m = a;
        }
        d2m /= sd;
        for (int j = 0; j + 1 < 64; j++) { double a = fabs(v[j+1] - v[j]); if (a > d1m) d1m = a; }
        d1m /= sd;
        /* linear trend resid: t = -1..1 step 2/63, tc = t - mean(t) */
        double tc[64], tmean = 0.0, tss = 0.0, slope, rsd = 0.0;
        for (int j = 0; j < 64; j++) tc[j] = -1.0 + 2.0 * j / 63.0;
        for (int j = 0; j < 64; j++) tmean += tc[j];
        tmean /= 64.0;
        for (int j = 0; j < 64; j++) tc[j] -= tmean;
        for (int j = 0; j < 64; j++) tss += tc[j] * tc[j];
        double vt = 0.0;
        for (int j = 0; j < 64; j++) vt += v[j] * tc[j];
        slope = vt / tss;
        for (int j = 0; j < 64; j++) {
            double r = v[j] - (m + slope * tc[j]);
            if (fabs(r) > f7) f7 = fabs(r);
            rsd += r * r;
        }
        rsd = sqrt(rsd / 64.0) + 1e-6;
        f7 /= rsd;
        int zc1 = 0, zc2 = 0;
        for (int j = 1; j < 32; j++)
            zc1 += ((v[j] - m < 0) != (v[j-1] - m < 0));
        for (int j = 33; j < 64; j++)
            zc2 += ((v[j] - m < 0) != (v[j-1] - m < 0));
        double e1 = 0, e2 = 0;
        for (int j = 1; j < 32; j++) { double dd = v[j] - v[j-1]; e1 += dd * dd; }
        for (int j = 33; j < 64; j++) { double dd = v[j] - v[j-1]; e2 += dd * dd; }
        e1 /= 31.0; e2 /= 31.0;
        double f[NF];
        f[0] = m; f[1] = sd - 1e-6; f[2] = f2; f[3] = d2m;
        f[4] = fabs(m2 - m1) / sd; f[5] = s2 - s1; f[6] = (double)zc2 / 32.0 - (double)zc1 / 32.0;
        f[7] = f7; f[8] = d1m; f[9] = log(e2 / (e1 + 1e-9) + 1e-9);
        double s = b;
        for (int j = 0; j < NF; j++) s += w[j] * ((f[j] - mu[j]) * inv[j]);
        unsigned char out = (s >= 0.0) ? 1 : 0;
        fwrite(&out, 1, 1, stdout);
        /* wrap in record framing: 4-byte length + 1 byte */
    }
    return 0;
}
```