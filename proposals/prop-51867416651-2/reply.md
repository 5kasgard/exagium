```hypothesis
Family: label-afeat — an analytic "anomaly feature" extractor (first/second differences, half-mean shift, range, and harmonic-power residuals from a small DFT bank: single-sinusoid residual, two-sinusoid residual, their gap, top-harmonic share) feeding a logistic head trained by deterministic full-batch gradient descent, plus an accuracy-maximizing decision threshold fitted on the training labels.
Why it should do well: the three anomaly types have crisp analytic signatures — spikes give huge second differences, level shifts give half-mean offset, frequency changes force a second harmonic (large resid1-resid2 gap). A 9-dimensional linear model on these features should separate the classes far better than 64 z-scored raw bytes through a linear table, while inference is ~15 cheap flops per sample (no 256-entry table lookups per byte), so it should also beat label-linear on cost per item.
Falsification: if dev accuracy of afeat does not exceed label-linear (and cost per item is not lower), the analytic features are not capturing the injected anomaly types and the family should be dropped.
```

```python
"""label-afeat: analytic anomaly features + logistic head for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features per window (dequantized v = b*8/255 - 4): mean|d1|, max|d1|, max|d2|, half-mean shift,
range, residual after best single harmonic, after best two harmonics, their gap, top-harmonic
share (harmonics m=1..12 of the window length). Weights: int32 magic 0x31464541, d, k, then
float32 mu[k], sd[k], w[k], bias, threshold."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x31464541
NH = 12
LR, ITERS, L2, SEED = 0.5, 4000, 1e-4, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n, d = v.shape
    dv = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    j = np.arange(d)
    ang = 2.0 * math.pi * np.outer(np.arange(1, NH + 1), j) / d
    cs, sn = np.cos(ang), np.sin(ang)
    P = ((v @ cs.T) ** 2 + (v @ sn.T) ** 2) * 2.0 / (d * d)
    energy = ((v - v.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    energy = np.maximum(energy, 1e-9)
    order = np.argsort(-P, axis=1)
    top1 = P[np.arange(n), order[:, 0]]
    top2 = P[np.arange(n), order[:, 1]]
    resid1 = np.maximum(energy - top1, 0.0)
    resid2 = np.maximum(energy - top1 - top2, 0.0)
    half = d // 2
    return np.stack([
        np.abs(dv).mean(1), np.abs(dv).max(1), np.abs(d2).max(1),
        v[:, half:].mean(1) - v[:, :half].mean(1),
        v.max(1) - v.min(1),
        resid1 / energy, resid2 / energy, (resid1 - resid2) / energy,
        top1 / energy,
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    k = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Zb = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    rng = np.random.default_rng(SEED)
    w = np.zeros(k + 1)
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-Zb @ w))
        g = Zb.T @ (p - y) / len(y)
        g[:k] += L2 * w[:k]
        w -= LR * g
    p = 1.0 / (1.0 + np.exp(-Zb @ w))
    best_t, best_acc = 0.5, -1.0
    for t in np.unique(np.concatenate([p, [0.5]])):
        acc = ((p > t) == (y > 0.5)).mean()
        if acc > best_acc:
            best_acc, best_t = acc, t
    out = struct.pack("<3i", MAGIC, d, k)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:k].astype("<f4").tobytes() + np.array([w[k], best_t], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-afeat inference: ./infer weights.bin in.rec N
 * Recomputes the 9 analytic anomaly features per 64-byte window (double precision),
 * standardizes with stored mu/sd, applies the logistic head and threshold; output
 * record is one byte (0 or 1). Weights validated for exact size. C11, libc+libm only. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NH 12
#define NF 9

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
    int32_t mg, d, k;
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&mg, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&k, wb + 8, 4);
    if (mg != 0x31464541 || d < 1 || d > 4096 || k != NF ||
        nw != 12 + 4L * (3 * k + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + k, *w = sd + k;
    float bias = w[k], thr = w[k + 1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[4096], P[NH];
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t kk; const unsigned char *xi = next_rec(x, nx, &pos, &kk);
        if ((int)kk != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, kk, d); return 3; }
        double mean = 0.0, vmin = 1e30, vmax = -1e30;
        for (int j = 0; j < d; j++) {
            v[j] = xi[j] * 8.0 / 255.0 - 4.0;
            mean += v[j];
            if (v[j] < vmin) vmin = v[j];
            if (v[j] > vmax) vmax = v[j];
        }
        mean /= d;
        double mad1 = 0.0, maxd1 = 0.0, maxd2 = 0.0, energy = 0.0;
        for (int j = 0; j < d; j++) { double e = v[j] - mean; energy += e * e; }
        if (energy < 1e-9) energy = 1e-9;
        for (int j = 1; j < d; j++) {
            double a = fabs(v[j] - v[j - 1]);
            mad1 += a; if (a > maxd1) maxd1 = a;
            if (j >= 2) { double b = fabs(v[j] - 2 * v[j - 1] + v[j - 2]); if (b > maxd2) maxd2 = b; }
        }
        mad1 /= (d - 1);
        int half = d / 2, h2 = d - half;
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < half; j++) m1 += v[j];
        for (int j = half; j < d; j++) m2 += v[j];
        m1 /= half; m2 /= h2;
        for (int m = 0; m < NH; m++) {
            double c = 0.0, s = 0.0;
            for (int j = 0; j < d; j++) {
                double a = 2.0 * M_PI * (m + 1) * j / d;
                c += v[j] * cos(a); s += v[j] * sin(a);
            }
            P[m] = (c * c + s * s) * 2.0 / ((double)d * d);
        }
        double t1 = 0.0, t2 = 0.0;
        for (int m = 0; m < NH; m++) {
            if (P[m] > t1) { t2 = t1; t1 = P[m]; }
            else if (P[m] > t2) t2 = P[m];
        }
        double r1 = energy - t1; if (r1 < 0) r1 = 0;
        double r2 = energy - t1 - t2; if (r2 < 0) r2 = 0;
        double F[NF] = { mad1, maxd1, maxd2, m2 - m1, vmax - vmin,
                         r1 / energy, r2 / energy, (r1 - r2) / energy, t1 / energy };
        double z = bias;
        for (int j = 0; j < NF; j++) {
            double sdj = sd[j] > 0 ? sd[j] : 1.0f;
            z += w[j] * ((F[j] - mu[j]) / sdj);
        }
        double p = 1.0 / (1.0 + exp(-z));
        out = p > thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```