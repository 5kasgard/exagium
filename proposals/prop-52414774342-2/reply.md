```hypothesis
Family: label-feats — handcrafted time-series anomaly features (max |x−median|, max first/second
difference, max two-segment mean shift, half-window zero-crossing gap, half-window std ratio,
dominant-frequency (DFT k=2..16) peak-location and peak-power gaps between halves, max residual
from a 5-point running median) fed to a z-scored multinomial logistic regression.
Why: the anomalies are spike / level shift / frequency change — each is a direct, near-linear
separable function of these features, whereas label-linear must learn them byte-wise with no
notion of time ordering. 9 features also make inference ~7x cheaper per item than the 64×C table.
Failure mode: if injected anomalies are subtle relative to the natural sinusoid variation
(noisy quantized bytes), the features saturate and dev accuracy lands at/below label-linear.
```

```python
"""label-feats: handcrafted anomaly features + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Weights: int32 magic 0x46454131, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x46454131
LR, ITERS, L2 = 0.1, 4000, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    y = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n, d = y.shape
    sd = np.maximum(y.std(1), 1e-3)
    med = np.median(y, 1)
    f = []
    f.append(np.abs(y - med[:, None]).max(1) / sd)                      # 0 spike
    f.append(np.abs(np.diff(y, axis=1)).max(1) / sd)                    # 1 max |dy|
    f.append(np.abs(np.diff(y, 2, axis=1)).max(1) / sd)                 # 2 max |d2y|
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(y, axis=1)], axis=1)
    tot = c[:, d:d + 1]
    ts = np.arange(8, d - 7)
    f.append(np.abs(c[:, ts] / ts - (tot - c[:, ts]) / (d - ts)).max(1) / sd)   # 3 shift
    zc1 = (y[:, 1:33] * y[:, 0:32] < 0).sum(1).astype(np.float64)
    zc2 = (y[:, 33:] * y[:, 32:64] < 0).sum(1).astype(np.float64)
    f.append(np.abs(zc1 - zc2))                                         # 4 zc gap
    s1 = np.maximum(y[:, :32].std(1), 1e-3)
    s2 = np.maximum(y[:, 32:].std(1), 1e-3)
    f.append(np.abs(np.log(s1 / s2)))                                   # 5 std ratio
    ang = 2 * np.pi * np.arange(d)[:, None] * np.arange(2, 17)[None, :] / d
    cs, sn = np.cos(ang), np.sin(ang)
    yc = y - y.mean(1, keepdims=True)
    p1 = (yc[:, :32] @ cs[:32]) ** 2 + (yc[:, :32] @ sn[:32]) ** 2
    p2 = (yc[:, 32:] @ cs[32:]) ** 2 + (yc[:, 32:] @ sn[32:]) ** 2
    f.append(np.abs(p1.argmax(1) - p2.argmax(1)).astype(np.float64))    # 6 freq loc gap
    f.append(np.abs(np.log(np.maximum(p1.max(1), 1e-9) / np.maximum(p2.max(1), 1e-9))))  # 7 freq power gap
    pad = np.pad(y, ((0, 0), (2, 2)), mode="edge")
    lm = np.median(np.stack([pad[:, i:i + d] for i in range(5)]), axis=0)
    f.append(np.abs(y - lm).max(1) / sd)                                # 8 running-median residual
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n, NF = F.shape
    mu = F.mean(0)
    sg = np.maximum(F.std(0), 1e-8)
    Z = (F - mu) / sg
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((NF, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, NF, C)
    out += mu.astype("<f4").tobytes() + sg.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feats: ./infer weights.bin in.rec N — 9 anomaly features + linear classifier.
 * Weights: int32 magic 0x46454131, F, C; float32 mu[F], sd[F], W[F][C], b[C]. */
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

#define D 64
#define NF 9

static void sort5(double *a) {
    for (int i = 1; i < 5; i++) { double v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; } a[j + 1] = v; }
}

static void features(const unsigned char *xb, double *f) {
    double y[D], ys[D], yc[D], mean = 0, v = 0, med, sd;
    for (int j = 0; j < D; j++) { y[j] = xb[j] * 8.0 / 255.0 - 4.0; mean += y[j]; }
    mean /= D;
    for (int j = 0; j < D; j++) { double e = y[j] - mean; v += e * e; yc[j] = e; }
    sd = sqrt(v / D); if (sd < 1e-3) sd = 1e-3;
    memcpy(ys, y, sizeof ys);
    for (int i = 1; i < D; i++) { double t = ys[i]; int j = i - 1;
        while (j >= 0 && ys[j] > t) { ys[j + 1] = ys[j]; j--; } ys[j + 1] = t; }
    med = 0.5 * (ys[31] + ys[32]);
    double m = 0;
    for (int j = 0; j < D; j++) { double a = fabs(y[j] - med); if (a > m) m = a; }
    f[0] = m / sd;
    m = 0;
    for (int j = 0; j + 1 < D; j++) { double a = fabs(y[j + 1] - y[j]); if (a > m) m = a; }
    f[1] = m / sd;
    m = 0;
    for (int j = 0; j + 2 < D; j++) { double a = fabs(y[j + 2] - 2 * y[j + 1] + y[j]); if (a > m) m = a; }
    f[2] = m / sd;
    double cum[D + 1]; cum[0] = 0;
    for (int j = 0; j < D; j++) cum[j + 1] = cum[j] + y[j];
    double tot = cum[D];
    m = 0;
    for (int t = 8; t <= D - 8; t++) {
        double a = fabs(cum[t] / t - (tot - cum[t]) / (D - t));
        if (a > m) m = a;
    }
    f[3] = m / sd;
    int zc1 = 0, zc2 = 0;
    for (int j = 0; j + 1 < D; j++)
        if (y[j] * y[j + 1] < 0) { if (j < 32) zc1++; else zc2++; }
    f[4] = fabs((double)zc1 - zc2);
    double m1 = 0, m2 = 0;
    for (int j = 0; j < 32; j++) m1 += y[j];
    for (int j = 32; j < D; j++) m2 += y[j];
    m1 /= 32; m2 /= 32;
    double v1 = 0, v2 = 0;
    for (int j = 0; j < 32; j++) v1 += (y[j] - m1) * (y[j] - m1);
    for (int j = 32; j < D; j++) v2 += (y[j] - m2) * (y[j] - m2);
    double s1 = sqrt(v1 / 32), s2 = sqrt(v2 / 32);
    if (s1 < 1e-3) s1 = 1e-3; if (s2 < 1e-3) s2 = 1e-3;
    f[5] = fabs(log(s1 / s2));
    int bi1 = 0, bi2 = 0; double bp1 = -1, bp2 = -1;
    double p1[15], p2[15];
    for (int k = 2; k <= 16; k++) {
        double pc = 0, ps = 0, q1c = 0, q1s = 0, q2c = 0, q2s = 0;
        for (int t = 0; t < D; t++) {
            double a = 2.0 * M_PI * k * t / D, co = cos(a), si = sin(a);
            pc += yc[t] * co; ps += yc[t] * si;
            if (t < 32) { q1c += yc[t] * co; q1s += yc[t] * si; }
            else { q2c += yc[t] * co; q2s += yc[t] * si; }
        }
        p1[k - 2] = q1c * q1c + q1s * q1s;
        p2[k - 2] = q2c * q2c + q2s * q2s;
        (void)pc; (void)ps;
        if (p1[k - 2] > bp1) { bp1 = p1[k - 2]; bi1 = k - 2; }
        if (p2[k - 2] > bp2) { bp2 = p2[k - 2]; bi2 = k - 2; }
    }
    f[6] = fabs((double)(bi1 > bi2 ? bi1 - bi2 : bi2 - bi1));
    if (bp1 < 1e-9) bp1 = 1e-9; if (bp2 < 1e-9) bp2 = 1e-9;
    f[7] = fabs(log(bp1 / bp2));
    m = 0;
    for (int j = 0; j < D; j++) {
        double w[5];
        for (int i = 0; i < 5; i++) {
            int t = j - 2 + i; if (t < 0) t = 0; if (t > D - 1) t = D - 1;
            w[i] = y[t];
        }
        sort5(w);
        double a = fabs(y[j] - w[2]); if (a > m) m = a;
    }
    f[8] = m / sd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454131) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > 4096 || C < 1 || C > 256 || nw != 12 + 4L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sg = mu + F, *W = sg + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += W[(long)j * C + c] * ((f[j] - (double)mu[j]) / (double)sg[j]);
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```