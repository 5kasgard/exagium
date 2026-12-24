```hypothesis
Family: label-resfeat — a fixed feature extractor (robust/spectral residual features: DFT power profile, dominant-frequency residual peak, best-split level shift, trend slope, high-frequency energy ratio, first-difference extremes) followed by a small class-weighted logistic regression.

Why it should do well: the three anomaly types (spike, level shift, frequency change) are each nearly linearly separable in this feature space — a spike shows as a huge residual peak after removing the dominant sinusoid, a level shift as a large best-split mean difference, a frequency change as a shift of the dominant DFT bin and a higher high-frequency energy ratio. Byte-wise logistic regression (label-linear) must learn these indirectly across 64 positions, so a 14-feature model should match or beat it with far lower inference cost (~64*31 DFT + O(64) scans per item, no 64x256 table lookups).

What would show it does not: if dev accuracy of label-resfeat is below label-linear (or equal with higher ns/item), the hand features miss anomaly structure and the family should be dropped.
```

```python
"""label-resfeat: hand-crafted spectral/robust features + class-weighted logistic regression
for fixed-size byte label tasks. Deterministic (seed 1), stdlib + numpy only.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: int32 magic 0x46545231, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, EPOCHS, BATCH = 0.02, 1e-4, 300, 256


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
    t = np.arange(x.shape[1], dtype=np.float64)
    N = x.shape[1]
    ks = np.arange(1, N // 2)
    ang = 2.0 * np.pi * np.outer(ks, t) / N
    cosk, sink = np.cos(ang), np.sin(ang)
    A, B = x @ cosk.T, x @ sink.T
    P = A * A + B * B
    tot = P.sum(1) + 1e-12
    dom = P.argmax(1)
    hf = P[:, N // 4:].sum(1) / tot                      # high-frequency energy ratio
    low1 = P[:, 0] / tot                                 # smoothness (power at k=1)
    idx = np.arange(n)
    a = 2.0 * A[idx, dom] / N
    b = 2.0 * B[idx, dom] / N
    rec = a[:, None] * cosk[dom] + b[:, None] * sink[dom]
    r = x - rec
    rs = r.std(1) + 1e-9
    rmax = np.abs(r).max(1) / rs                         # residual spike size
    rcnt = (np.abs(r) > 3.0 * rs).sum(1).astype(np.float64)
    mean = x.mean(1)
    std = x.std(1) + 1e-9
    d1 = np.diff(x, axis=1)
    dmax, dmin, dstd = d1.max(1), d1.min(1), d1.std(1)
    half = x.shape[1] // 2
    hdiff = x[:, :half].mean(1) - x[:, half:].mean(1)    # fixed-split level shift
    cs = np.cumsum(x, axis=1)
    tots = cs[:, -1]
    s = np.arange(8, x.shape[1] - 7)
    pre = cs[:, s - 1] / s.astype(np.float64)
    suf = (tots[:, None] - cs[:, s - 1]) / (x.shape[1] - s).astype(np.float64)
    shift = np.abs(pre - suf).max(1)                     # best-split level shift
    tc = t - t.mean()
    slope = ((x - mean[:, None]) @ tc) / (tc @ tc)
    med = np.median(x, axis=1)
    dev = np.abs(x - med[:, None]).max(1) / std
    return np.stack([mean, std, dmax, dmin, dstd, hdiff, hf, dom.astype(np.float64),
                     rmax, rcnt, shift, slope, low1, dev], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F0 = features(X)
    mu = F0.mean(0)
    sd = F0.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F0 - mu) / sd
    n = len(y)
    n1 = max(int((y == 1).sum()), 1)
    n0 = n - n1
    wgt = np.where(y == 1, n / (2.0 * n1), n / (2.0 * max(n0, 1)))
    rng = np.random.default_rng(SEED)
    W = np.zeros((F0.shape[1], C), np.float64)
    bb = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(bb); vb = np.zeros_like(bb)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idb = order[s:s + BATCH]
            zb, yb, wb = Z[idb], y[idb], wgt[idb]
            sc = zb @ W + bb
            sc -= sc.max(1, keepdims=True)
            P = np.exp(sc)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yb)), yb] -= 1.0
            P *= wb[:, None]
            gW = zb.T @ P / len(yb) + L2 * W
            gb = P.sum(0) / len(yb)
            t += 1
            for p, g, m, v in ((W, gW, mW, vW), (bb, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x46545231, F0.shape[1], C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + bb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat inference: ./infer weights.bin in.rec N
 * Recomputes the same 14 features in double precision, applies the linear model,
 * writes one byte (argmax class) per record. Weights: see train.py. */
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

static double features(const unsigned char *xb, int d, double *F) {
    double x[64];
    if (d > 64) d = 64;
    for (int i = 0; i < d; i++) x[i] = xb[i] * (8.0 / 255.0) - 4.0;
    int K = d / 2 - 1; /* k = 1..K */
    double tot = 0.0, bestp = -1.0, low1 = 0.0, hf = 0.0;
    int dom = 1;
    static double A[64], B[64], P[64];
    for (int k = 1; k <= K; k++) {
        double a = 0, b = 0;
        for (int i = 0; i < d; i++) {
            double ang = 2.0 * M_PI * k * i / d;
            a += x[i] * cos(ang); b += x[i] * sin(ang);
        }
        A[k] = a; B[k] = b; P[k] = a * a + b * b;
        tot += P[k];
        if (P[k] > bestp) { bestp = P[k]; dom = k; }
        if (k >= d / 4) hf += P[k];
        if (k == 1) low1 = P[k];
    }
    tot += 1e-12;
    hf /= tot; low1 /= tot;
    /* residual vs dominant sinusoid */
    double a = 2.0 * A[dom] / d, b = 2.0 * B[dom] / d, rs2 = 0.0, rmax = 0.0;
    static double r[64];
    double rmean = 0.0;
    for (int i = 0; i < d; i++) {
        double ang = 2.0 * M_PI * dom * i / d;
        r[i] = x[i] - (a * cos(ang) + b * sin(ang));
        rmean += r[i];
    }
    rmean /= d;
    for (int i = 0; i < d; i++) { r[i] -= rmean; rs2 += r[i] * r[i]; if (fabs(r[i]) > rmax) rmax = fabs(r[i]); }
    double rs = sqrt(rs2 / d) + 1e-9;
    rmax /= rs;
    int rcnt = 0;
    for (int i = 0; i < d; i++) if (fabs(r[i]) > 3.0 * rs) rcnt++;
    /* base stats */
    double mean = 0, m2 = 0, med;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    static double xs[64];
    for (int i = 0; i < d; i++) { double v = x[i] - mean; m2 += v * v; xs[i] = x[i]; }
    double std = sqrt(m2 / d) + 1e-9;
    for (int i = 1; i < d; i++) { double v = xs[i]; int j = i - 1; while (j >= 0 && xs[j] > v) { xs[j + 1] = xs[j]; j--; } xs[j + 1] = v; }
    med = (d % 2) ? xs[d / 2] : 0.5 * (xs[d / 2 - 1] + xs[d / 2]);
    double dmax = -1e30, dmin = 1e30, dm2 = 0;
    for (int i = 1; i < d; i++) {
        double v = x[i] - x[i - 1];
        if (v > dmax) dmax = v; if (v < dmin) dmin = v; dm2 += v * v;
    }
    double dstd = sqrt(dm2 / (d - 1));
    int half = d / 2, h1 = 0, h2 = 0;
    for (int i = 0; i < d; i++) { if (i < half) h1 += x[i]; else h2 += x[i]; }
    double hdiff = (double)h1 / half - (double)h2 / (d - half);
    double shift = 0.0, totx = 0.0;
    for (int i = 0; i < d; i++) totx += x[i];
    double cs = 0.0;
    for (int s = 8; s <= d - 8; s++) {
        cs += x[s - 1];
        double pre = cs / s, suf = (totx - cs) / (double)(d - s);
        if (fabs(pre - suf) > shift) shift = fabs(pre - suf);
    }
    /* slope */
    double tmean = (d - 1) / 2.0, num = 0, den = 0;
    for (int i = 0; i < d; i++) { double tc = i - tmean; num += (x[i] - mean) * tc; den += tc * tc; }
    double slope = num / den;
    double dev = 0.0;
    for (int i = 0; i < d; i++) if (fabs(x[i] - med) / std > dev) dev = fabs(x[i] - med) / std;
    F[0] = mean; F[1] = std; F[2] = dmax; F[3] = dmin; F[4] = dstd; F[5] = hdiff;
    F[6] = hf; F[7] = (double)dom; F[8] = rmax; F[9] = (double)rcnt; F[10] = shift;
    F[11] = slope; F[12] = low1; F[13] = dev;
    return 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || (wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24) != 0x46545231) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    if (F < 1 || F > 1024 || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + F;
    const float *W = sd + F, *bb = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double Fv[64], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, (int)k, Fv);
        int Cc = C;
        for (int c = 0; c < Cc; c++) {
            double s = bb[c];
            for (int j = 0; j < F; j++) s += (double)W[(long)j * C + c] * ((Fv[j] - mu[j]) / sd[j]);
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```