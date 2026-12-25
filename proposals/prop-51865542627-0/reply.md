```hypothesis
Family: label-anofeat — a small hand-crafted time-series anomaly feature set (spike, level-shift, cusum,
high-frequency energy, half-window dispersion ratio, smooth-residual, slope, kurtosis) computed from the
dequantized 64-sample window, followed by L2-regularized logistic regression.
Why: the anomalies are structural (±8sd spikes, +6sd level shifts, frequency changes), so 8 interpretable
features aligned with the three injection types separate the classes far better than 64 per-byte z-scored
linear taps, which must waste capacity learning shift-invariant detectors. Cost per item is ~64 flops-ish
(sort of 64 elements) — cheaper than a 64×2 table dot product.
The train step is closed-form-free but deterministic (no RNG), so byte-identical reruns hold.
Failure mode: if sinusoid frequency/phase diversity makes these features overlap heavily between classes,
dev accuracy will fall to the majority floor (~0.895) or below label-linear; then this family should be dropped.
```

```python
"""label-anofeat: hand-crafted anomaly features + logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (on dequantized v = byte*8/255 - 4, all normalized by window sd):
  0 max|v-median|/sd            (spike)
  1 max |mean(v[i:i+8])-mean(v[i-8:i])|/sd, i=8..52 step 4   (level shift)
  2 max|cumsum(v-mean)|/(8*sd)  (cusum / level)
  3 sd(second difference)/sd    (high-frequency energy / frequency change)
  4 |sd(second half)-sd(first half)|/sd
  5 max|v - 3-tap mean|/sd      (spike/level residual)
  6 |lsq slope|*32/sd           (trend / shift)
  7 excess kurtosis of (v-mean)/sd
Weights: int32 magic 0x31464131, int32 NF=8; float32 mu[NF], sd[NF], w[NF], b. Score = b + w.z; class 1 iff > 0."""
import json, struct, sys

import numpy as np

MAGIC = 0x31464131
NF = 8
LR, L2, STEPS = 0.3, 1e-3, 3000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n = V.shape[0]
    F = np.empty((n, NF), dtype=np.float64)
    mean = V.mean(1, keepdims=True)
    sd = np.sqrt(((V - mean) ** 2).mean(1, keepdims=True))
    sd = np.maximum(sd, 1e-9)
    s = sd[:, 0]
    med = np.median(V, 1, keepdims=True)
    F[:, 0] = np.abs(V - med).max(1) / s
    best = np.zeros(n)
    for i in range(8, 53, 4):
        d = np.abs(V[:, i:i + 8].mean(1) - V[:, i - 8:i].mean(1))
        best = np.maximum(best, d)
    F[:, 1] = best / s
    c = np.cumsum(V - mean, 1)
    F[:, 2] = np.abs(c).max(1) / (8.0 * s)
    d2 = V[:, 2:] - 2.0 * V[:, 1:-1] + V[:, :-2]
    F[:, 3] = d2.std(1) / s
    F[:, 4] = np.abs(V[:, 32:].std(1) - V[:, :32].std(1)) / s
    sm = (V[:, :-2] + V[:, 1:-1] + V[:, 2:]) / 3.0
    F[:, 5] = np.abs(V[:, 1:-1] - sm).max(1) / s
    t = np.arange(64.0)
    t0 = t - t.mean()
    slope = ((V - mean) * t0).sum(1) / (t0 ** 2).sum()
    F[:, 6] = np.abs(slope) * 32.0 / s
    z = (V - mean) / sd
    F[:, 7] = (z ** 4).mean(1) - 3.0
    return F


def main():
    json.load(open(sys.argv[1]))  # card (fixed 64-byte ordinal input; shape checked below)
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = features(V)
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (F - mu) / sd
    n = len(y)
    w = np.zeros(NF)
    b = 0.0
    for _ in range(STEPS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        w -= LR * g
        b -= LR * gb
    out = struct.pack("<2i", MAGIC, NF)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Features must match train.py exactly (numpy conventions: population sd, even-n median = mean of middles).
 * Weights: int32 magic, int32 NF; float32 mu[NF], sd[NF], w[NF], b. Output: one byte, 1 iff score > 0. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 8
#define D 64
#define MAGIC 0x31464131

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median64(double *a) { /* sorts a in place */
    qsort(a, D, sizeof(double), cmpd);
    return 0.5 * (a[31] + a[32]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, hnf;
    memcpy(&magic, wb, 4); memcpy(&hnf, wb + 4, 4);
    if (magic != MAGIC || hnf != NF || nw != 8 + 4L * (3 * NF + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8), *sd = mu + NF, *w = sd + NF;
    float bf; memcpy(&bf, wb + 8 + 4L * 3 * NF, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[D], srt[D], c[D];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double mean = 0.0;
        for (int j = 0; j < D; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += v[j]; }
        mean /= D;
        double ss = 0.0;
        for (int j = 0; j < D; j++) { double d = v[j] - mean; ss += d * d; }
        double s = sqrt(ss / D); if (s < 1e-9) s = 1e-9;
        double F[NF];
        memcpy(srt, v, sizeof(v));
        double med = median64(srt);
        double m0 = 0.0;
        for (int j = 0; j < D; j++) { double d = fabs(v[j] - med); if (d > m0) m0 = d; }
        F[0] = m0 / s;
        double best = 0.0;
        for (int i0 = 8; i0 <= 52; i0 += 4) {
            double a = 0.0, bb = 0.0;
            for (int j = i0 - 8; j < i0; j++) bb += v[j];
            for (int j = i0; j < i0 + 8; j++) a += v[j];
            a /= 8.0; bb /= 8.0;
            double d = fabs(a - bb); if (d > best) best = d;
        }
        F[1] = best / s;
        double cs = 0.0, m2 = 0.0;
        for (int j = 0; j < D; j++) { cs += v[j] - mean; c[j] = cs; if (fabs(cs) > m2) m2 = fabs(cs); }
        F[2] = m2 / (8.0 * s);
        double d2m = 0.0, d2s = 0.0; int nd2 = D - 2;
        for (int j = 0; j < nd2; j++) d2m += v[j + 2] - 2.0 * v[j + 1] + v[j];
        d2m /= nd2;
        for (int j = 0; j < nd2; j++) { double d = v[j + 2] - 2.0 * v[j + 1] + v[j] - d2m; d2s += d * d; }
        F[3] = sqrt(d2s / nd2) / s;
        double s1m = 0.0, s2m = 0.0;
        for (int j = 32; j < D; j++) s1m += v[j];
        for (int j = 0; j < 32; j++) s2m += v[j];
        s1m /= 32.0; s2m /= 32.0;
        double q1 = 0.0, q2 = 0.0;
        for (int j = 32; j < D; j++) q1 += (v[j] - s1m) * (v[j] - s1m);
        for (int j = 0; j < 32; j++) q2 += (v[j] - s2m) * (v[j] - s2m);
        F[4] = fabs(sqrt(q1 / 32.0) - sqrt(q2 / 32.0)) / s;
        double m5 = 0.0;
        for (int j = 1; j < D - 1; j++) {
            double sm = (v[j - 1] + v[j] + v[j + 1]) / 3.0;
            double d = fabs(v[j] - sm); if (d > m5) m5 = d;
        }
        F[5] = m5 / s;
        double tsum = 0.0, tt = 0.0, sl = 0.0;
        for (int j = 0; j < D; j++) { double t0 = j - 31.5; tsum += (v[j] - mean) * t0; tt += t0 * t0; }
        sl = tsum / tt;
        F[6] = fabs(sl) * 32.0 / s;
        double k4 = 0.0;
        for (int j = 0; j < D; j++) { double z = (v[j] - mean) / s; k4 += z * z * z * z; }
        F[7] = k4 / D - 3.0;
        double score = b;
        for (int f = 0; f < NF; f++) {
            double z = (F[f] - (double)mu[f]);
            double d = (double)sd[f];
            if (d < 1e-9) d = 1.0;
            score += (double)w[f] * (z / d);
        }
        unsigned char out = score > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```