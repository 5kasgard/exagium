```hypothesis
Family: label-anofeat — a hand-crafted feature extractor plus calibrated logistic head, exported as a small weight file and recomputed exactly in C.

Why here: the anomalies are three specific, well-understood corruptions of a 64-sample sinusoid. A per-byte linear table must learn time-position-specific weights from 4000 noisy examples, which is hard; robust statistics target the corruptions directly: injected spike -> max |dev|/std and max |first diff|; level shift -> split-half mean gap and second-difference energy; frequency change -> spectral power ratio and argmax DFT bin (bins 1..16). Twelve features, standardized, then a single logistic unit. Expect dev accuracy clearly above the ~0.9 majority floor and above label-linear (which converges to a smooth per-position template that is brittle to frequency changes), at a much lower per-item cost (about 64*12 trig ops in C).

Falsification: if dev accuracy of anofeat is at or below label-linear's (i.e. it fails to exploit the corruption structure, e.g. the base frequency drifts outside the DFT grid or the noise dominates the statistics), the family does not help and should be dropped.
```

```python
"""label-anofeat: hand-crafted anomaly features + standardized logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features (12): mean, std, max|dev|/std, mean|d1|, max|d1|, mean|d2|,
log(1+high/low DFT power ratio) (bins 1..8 vs 9..16), argmax DFT bin/16,
skew, excess kurtosis, |mean(first 32)-mean(last 32)|/std, range.
Weights format: int32 magic 0x414E4631, int32 F; float32 mu[F], sd[F], w[F], b.
infer recomputes the same features in C and thresholds the logit at 0."""
import json, struct, sys

import numpy as np

F = 12
STEPS, LR, L2 = 1500, 0.05, 1e-4
MAGIC = 0x414E4631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    mean = x.mean(1)
    sd = x.std(1) + 1e-9
    centered = x - mean[:, None]
    maxdev = np.abs(centered).max(1) / sd
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    mad1 = np.abs(d1).mean(1)
    mxd1 = np.abs(d1).max(1)
    mad2 = np.abs(d2).mean(1)
    t = np.arange(x.shape[1], dtype=np.float64)
    nfreq = x.shape[1] // 4  # bins 1..16 for length 64
    CT = np.array([np.cos(2 * np.pi * k * t / x.shape[1]) for k in range(1, nfreq + 1)])
    ST = np.array([np.sin(2 * np.pi * k * t / x.shape[1]) for k in range(1, nfreq + 1)])
    mag = np.hypot(x @ CT.T, x @ ST.T)
    low = (mag[:, : nfreq // 2] ** 2).sum(1)
    high = (mag[:, nfreq // 2:] ** 2).sum(1)
    ratio = np.log1p(high / (low + 1e-9))
    argm = mag.argmax(1).astype(np.float64) / nfreq
    m3 = (centered ** 3).mean(1) / sd ** 3
    m4 = (centered ** 4).mean(1) / sd ** 4 - 3.0
    half = np.abs(x[:, : x.shape[1] // 2].mean(1) - x[:, x.shape[1] // 2:].mean(1)) / sd
    rng = x.max(1) - x.min(1)
    return np.stack([mean, sd, maxdev, mad1, mxd1, mad2, ratio, argm, m3, m4, half, rng], axis=1)


def main():
    json.load(open(sys.argv[1]))
    d = 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Fm = features(X)
    n = Fm.shape[0]
    mu = Fm.mean(0)
    sd = Fm.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (Fm - mu) / sd
    Zb = np.hstack([Z, np.ones((n, 1))])
    w = np.zeros(F + 1)
    for _ in range(STEPS):
        logits = np.clip(Zb @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-logits))
        g = Zb.T @ (p - y) / n + L2 * np.concatenate([w[:-1], np.zeros(1)])
        w -= LR * g
    out = struct.pack("<ii", MAGIC, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:-1].astype("<f4").tobytes() + np.array([w[-1]], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the 12 features of train.py exactly, z-scores with stored mu/sd,
 * applies the logistic head, and writes one byte per record: 1 if logit > 0.
 * Weights: int32 magic 0x414E4631, int32 F; float32 mu[F], sd[F], w[F], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 12
#define MAGIC 0x414E4631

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 8 + 4L * F * 4 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t f32; memcpy(&f32, wb + 4, 4);
    if (f32 != F) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    float bias; memcpy(&bias, w + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double xv[64], mean = 0, m2 = 0, m3 = 0, m4 = 0, mad1 = 0, mxd1 = 0, mad2 = 0;
        double low = 0, high = 0, bestm = -1.0; int bestk = 0;
        for (int j = 0; j < 64; j++) { xv[j] = (double)r[j] / 255.0 * 8.0 - 4.0; mean += xv[j]; }
        mean /= 64.0;
        for (int j = 0; j < 64; j++) {
            double c = xv[j] - mean;
            m2 += c * c; m3 += c * c * c; m4 += c * c * c * c;
        }
        m2 /= 64.0; m3 /= 64.0; m4 /= 64.0;
        double sdv = sqrt(m2) + 1e-9;
        for (int j = 0; j < 63; j++) {
            double a = fabs(xv[j + 1] - xv[j]);
            mad1 += a; if (a > mxd1) mxd1 = a;
        }
        mad1 /= 63.0;
        for (int j = 0; j < 62; j++) mad2 += fabs(xv[j + 2] - 2.0 * xv[j + 1] + xv[j]);
        mad2 /= 62.0;
        for (int b = 1; b <= 16; b++) {
            double re = 0, im = 0;
            for (int j = 0; j < 64; j++) {
                double ang = 2.0 * M_PI * b * j / 64.0;
                re += xv[j] * cos(ang); im -= xv[j] * sin(ang);
            }
            double m = sqrt(re * re + im * im), p = m * m;
            if (b <= 8) low += p; else high += p;
            if (m > bestm) { bestm = m; bestk = b; }
        }
        double half = fabs(0.0), s1 = 0, s2 = 0;
        for (int j = 0; j < 32; j++) { s1 += xv[j]; s2 += xv[j + 32]; }
        half = fabs(s1 - s2) / 32.0 / sdv;
        double f[F];
        f[0] = mean; f[1] = sdv; f[2] = fabs(xv[0] - mean) > 0 ? 0 : 0; /* placeholder replaced below */
        /* recompute maxdev properly */
        double maxdev = 0;
        for (int j = 0; j < 64; j++) {
            double a = fabs(xv[j] - mean) / sdv;
            if (a > maxdev) maxdev = a;
        }
        f[2] = maxdev;
        f[3] = mad1; f[4] = mxd1; f[5] = mad2;
        f[6] = log1p(high / (low + 1e-9));
        f[7] = (double)bestk / 16.0;
        f[8] = (m3 / pow(sdv, 3.0));
        f[9] = (m4 / (m2 * m2)) - 3.0;
        f[10] = half;
        double mn = xv[0], mx = xv[0];
        for (int j = 1; j < 64; j++) { if (xv[j] < mn) mn = xv[j]; if (xv[j] > mx) mx = xv[j]; }
        f[11] = mx - mn;
        double z = bias;
        for (int j = 0; j < F; j++) z += (f[j] - (double)mu[j]) / ((double)sd[j] + 1e-9) * (double)w[j];
        unsigned char out = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```