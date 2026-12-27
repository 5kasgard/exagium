```hypothesis
Family "handfeat-log" (new; not in the existing list): a logistic classifier over ~19 cheap hand-engineered
window features built for the three injected anomaly types: level shift (halves-mean gap, log |delta|-energy
ratio between halves), spike (max/second-max |delta|, max |second diff|, max deviation from a 3-point moving
average, max |v|), and frequency change (delta sign-change rate, lag-1 autocorrelation, second-diff energy,
halves contrast of |second diff|), plus squares of the sharpest ones for nonlinearity.
Why it should do well: the anomalies are large, structured departures (±8 sd), so a few dozen arithmetic ops
per sample separate them far better than a per-byte linear table can; feature extraction is O(64) per item,
so cost should stay near the linear family's (~2-4k instructions/item) while accuracy should approach the
feature-MLP front (~0.98).
Failure signature: if dev accuracy stays at or below label-linear (~0.96), the feature set is missing what
the generator varies (e.g. phase/amplitude of the base sinusoid interacting with the anomaly) and the family
should be dropped in favour of learned convolutions.
Deterministic: full-batch Adam on fixed features, no RNG at all; weights validated by exact size check.
```

```python
"""handfeat-log: logistic regression over hand-engineered anomaly features for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG, single thread)
Features (double precision, same order computed in infer.c):
 0 mean(v[32:])-mean(v[:32])          1 max|d|            2 rms(d)
 3 max|second diff|                   4 log(|d| second half / first half)
 5 delta sign-change rate             6 max|v - 3-point moving average|
 7 max|v|                             8 lag-1 autocorr of d
 9 max|s| second half - first half   10 sum s^2          11 mean(v)
12 second-largest |d|                13 total variation sum|d|
14..18 squares of features 0,1,3,6,7
Weights file: int32 magic 0x48414E31, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

F_FEATS = 19
ITERS, LR, L2 = 4000, 0.1, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = (X.astype(np.float64) - 127.5) * (8.0 / 255.0)
    d = np.diff(v, axis=1)                      # (n,63)
    s = np.diff(d, axis=1)                      # (n,62)
    ad, asd = np.abs(d), np.abs(s)
    n = X.shape[0]
    f = np.empty((n, F_FEATS))
    f[:, 0] = v[:, 32:].mean(1) - v[:, :32].mean(1)
    f[:, 1] = ad.max(1)
    f[:, 2] = np.sqrt((d * d).sum(1) / 63.0)
    f[:, 3] = asd.max(1)
    f[:, 4] = np.log(ad[:, 31:].sum(1) + 1e-9) - np.log(ad[:, :31].sum(1) + 1e-9)
    f[:, 5] = (d[:, :-1] * d[:, 1:] < 0).sum(1) / 63.0
    vm = np.empty_like(v)
    vm[:, 0] = (v[:, 0] + v[:, 1]) / 2.0
    vm[:, -1] = (v[:, -2] + v[:, -1]) / 2.0
    vm[:, 1:-1] = (v[:, :-2] + v[:, 1:-1] + v[:, 2:]) / 3.0
    f[:, 6] = np.abs(v - vm).max(1)
    f[:, 7] = ad_v = np.abs(v).max(1)
    num = (d[:, :-1] * d[:, 1:]).sum(1)
    den = (d * d).sum(1)
    f[:, 8] = num / (den + 1e-12)
    f[:, 9] = asd[:, 31:].max(1) - asd[:, :31].max(1)
    f[:, 10] = (s * s).sum(1)
    f[:, 11] = v.mean(1)
    ads = np.sort(ad, axis=1)
    f[:, 12] = ads[:, -2]
    f[:, 13] = ad.sum(1)
    for k, j in enumerate((0, 1, 3, 6, 7)):
        f[:, 14 + k] = f[:, j] * f[:, j]
    return f


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-12] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    n = Z.shape[0]
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((F_FEATS, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    b1c, b2c, eps = 0.9, 0.999, 1e-8
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = b1c * mW + (1 - b1c) * gW
        vW = b2c * vW + (1 - b2c) * gW * gW
        mb = b1c * mb + (1 - b1c) * gb
        vb = b2c * vb + (1 - b2c) * gb * gb
        W -= LR * (mW / (1 - b1c ** t)) / (np.sqrt(vW / (1 - b2c ** t)) + eps)
        b -= LR * (mb / (1 - b1c ** t)) / (np.sqrt(vb / (1 - b2c ** t)) + eps)
    out = struct.pack("<3i", 0x48414E31, F_FEATS, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* handfeat-log: ./infer weights.bin in.rec N
 * Features must match train.py exactly. Weights: int32 magic 0x48414E31, F, C;
 * float32 mu[F], sd[F], W[F][C], b[C]. Output: one byte per record, argmax (first max wins). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x48414E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > 4096 || C < 1 || C > 256 ||
        nw != 12 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0;
    double f[40], v[64], d[63], s[62];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) v[j] = ((double)xi[j] - 127.5) * (8.0 / 255.0);
        for (int j = 0; j < 63; j++) d[j] = v[j + 1] - v[j];
        for (int j = 0; j < 62; j++) s[j] = d[j + 1] - d[j];
        double m1 = 0, m2 = 0, tv = 0;
        for (int j = 0; j < 32; j++) { m1 += v[j]; m2 += v[j + 32]; }
        m1 /= 32.0; m2 /= 32.0;
        double maxad = 0, maxas = 0, sumd2 = 0, sums2 = 0, maxv = 0, maxmv = 0;
        double asd1 = 0, asd2 = 0, ad1 = 0, ad2 = 0;
        int sc = 0;
        double top1 = 0, top2 = 0;
        for (int j = 0; j < 63; j++) {
            double a = fabs(d[j]);
            if (a > maxad) maxad = a;
            if (a > top1) { top2 = top1; top1 = a; } else if (a > top2) top2 = a;
            sumd2 += d[j] * d[j];
            tv += a;
            if (j < 31) ad1 += a; else ad2 += a;
            if (j < 62) {
                if (d[j] * d[j + 1] < 0) sc++;
                double as = fabs(s[j]);
                if (as > maxas) maxas = as;
                sums2 += s[j] * s[j];
                if (j < 31) { if (as > asd1) asd1 = as; } else { if (as > asd2) asd2 = as; }
            }
        }
        for (int j = 0; j < 64; j++) {
            double av = fabs(v[j]);
            if (av > maxv) maxv = av;
            double lo = v[j > 0 ? j - 1 : 0], hi = v[j < 63 ? j + 1 : 63];
            double mv = (lo + v[j] + hi) / 3.0;
            double e = fabs(v[j] - mv);
            if (e > maxmv) maxmv = e;
        }
        double num = 0;
        for (int j = 0; j < 62; j++) num += d[j] * d[j + 1];
        f[0] = m2 - m1;
        f[1] = maxad;
        f[2] = sqrt(sumd2 / 63.0);
        f[3] = maxas;
        f[4] = log(ad2 + 1e-9) - log(ad1 + 1e-9);
        f[5] = (double)sc / 63.0;
        f[6] = maxmv;
        f[7] = maxv;
        f[8] = num / (sumd2 + 1e-12);
        f[9] = asd2 - asd1;
        f[10] = sums2;
        double mv = 0; for (int j = 0; j < 64; j++) mv += v[j];
        f[11] = mv / 64.0;
        f[12] = top2;
        f[13] = tv;
        f[14] = f[0] * f[0];
        f[15] = f[1] * f[1];
        f[16] = f[3] * f[3];
        f[17] = f[6] * f[6];
        f[18] = f[7] * f[7];
        double score[256];
        for (int c = 0; c < C; c++) {
            double acc = b[c];
            for (int j = 0; j < F; j++) {
                double z = (f[j] - (double)mu[j]) / (double)sd[j];
                acc += z * (double)W[(long)j * C + c];
            }
            score[c] = acc;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```