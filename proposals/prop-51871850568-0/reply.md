```hypothesis
Family: label-sigfeat — a hand-crafted signal-feature linear model for anomaly windows.
The card says each 64-byte item is a noisy sinusoid; anomalies are a spike (+-8 sd), a level shift (+6 sd), or a
frequency change. These are exactly captured by a few cheap features computed in C: (1) max/mean |residual from a
9-tap moving average| and max |second difference| (spikes), (2) mean of second half minus first half (level shift),
(3) log ratio of squared-first-difference energy between the two halves plus total diff energy (frequency change),
plus overall level and spread. A standardized L2 logistic regression (Newton, deterministic) with a decision
threshold tuned only on the tuning split should beat table logistic regression (label-linear), which must learn the
sensor geometry from scratch. Fail signal: dev accuracy <= label-linear, or the tuned threshold does not move dev
accuracy above the majority floor marginally.
```

```python
"""Signal-feature logistic regression for the anomaly task (label-sigfeat).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread, numpy only)
Each 64-byte window is dequantized to floats, 8 hand-crafted features are computed (moving-average residual
max/mean/energy, half-difference, max second difference, half-energy ratio of first differences, total diff energy,
mean level), standardized, and fit with L2 logistic regression via Newton's method. The decision threshold is tuned
on the tuning split (last 20% of train.in, file order), then the model is retrained on all of train.
Weights: int32 magic 0x31474653, d=64, nfeat=8, classes=2, then float64 mu[8], sd[8], w[8], double bias."""
import json, struct, sys

import numpy as np

MAGIC, D, NF = 0x31474653, 64, 8
L2, ITERS = 1e-3, 25


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = x.shape[0]
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(x, axis=1)], axis=1)
    idx = np.arange(D)
    lo, hi = np.maximum(0, idx - 4), np.minimum(D - 1, idx + 4)
    sm = (c[:, hi + 1] - c[:, lo]) / (hi - lo + 1)
    r = x - sm
    f0 = np.abs(r).max(1)
    f1 = np.abs(r).mean(1)
    f2 = (r * r).mean(1)
    f3 = x[:, D // 2:].mean(1) - x[:, :D // 2].mean(1)
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    f4 = np.abs(d2).max(1)
    d1 = np.diff(x, axis=1)
    e1 = (d1[:, :31] ** 2).mean(1)
    e2 = (d1[:, 32:] ** 2).mean(1)
    f5 = np.log((e2 + 1e-6) / (e1 + 1e-6))
    f6 = (d1 * d1).mean(1)
    f7 = x.mean(1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7], axis=1)


def fit(F, y, mu, sd):
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((len(y), 1))], axis=1)
    w = np.zeros(Z.shape[1])
    A = Z.T @ Z / len(y)
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = Z.T @ (p - y) / len(y)
        g[:-1] += L2 * w[:-1]
        H = A * (p * (1 - p)).mean()
        H[:-1, :-1] += L2 * np.eye(NF)
        H += 1e-9 * np.eye(Z.shape[1])
        w -= np.linalg.solve(H, g)
    return w


def main():
    json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    # tuning split: last 20% by file order; tune threshold there, then retrain on everything
    n = len(y)
    ntr = n - n // 5
    w = fit(F[:ntr], y[:ntr], mu, sd)
    m = ((F[:ntr] - mu) / sd) @ w[:-1] + w[-1]
    best_d, best_a = 0.0, ((m > 0) == (y[:ntr] > 0.5)).mean()
    for d in np.arange(-3.0, 3.0001, 0.01):
        a = (((m + d) > 0) == (y[:ntr] > 0.5)).mean()
        if a > best_a:
            best_a, best_d = a, float(d)
    w = fit(F, y, mu, sd)
    out = struct.pack("<4i", MAGIC, D, NF, 2)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w[:-1].astype("<f8").tobytes() + struct.pack("<d", w[-1] + best_d)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Reads N records of 64 bytes each, computes the same 8 hand-crafted features as train.py, applies a standardized
 * linear logistic score, and writes one byte (class 0/1) per record. Weights: int32 magic 0x31474653, d, nfeat,
 * classes, then float64 mu[nfeat], sd[nfeat], w[nfeat], double bias. Size is validated; no reads past buffers. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 8
#define MAGIC 0x31474653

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

static void feats(const unsigned char *p, double *f) {
    double x[D], c[D + 1], f1 = 0, f2 = 0, s2 = 0, f4 = 0, e1 = 0, e2 = 0, f6 = 0;
    c[0] = 0.0;
    for (int i = 0; i < D; i++) { x[i] = p[i] / 255.0 * 8.0 - 4.0; c[i + 1] = c[i] + x[i]; s2 += x[i]; }
    double f0 = 0.0;
    for (int i = 0; i < D; i++) {
        int lo = i - 4 < 0 ? 0 : i - 4, hi = i + 4 > D - 1 ? D - 1 : i + 4;
        double sm = (c[hi + 1] - c[lo]) / (double)(hi - lo + 1);
        double r = x[i] - sm, a = r < 0 ? -r : r;
        if (a > f0) f0 = a;
        f1 += a; f2 += r * r;
    }
    for (int i = 1; i < D - 1; i++) {
        double dd = x[i + 1] - 2.0 * x[i] + x[i - 1], a = dd < 0 ? -dd : dd;
        if (a > f4) f4 = a;
    }
    for (int i = 0; i < D - 1; i++) {
        double dd = x[i + 1] - x[i];
        f6 += dd * dd;
        if (i <= 30) e1 += dd * dd;
        if (i >= 32) e2 += dd * dd;
    }
    f[0] = f0; f[1] = f1 / D; f[2] = f2 / D;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < D / 2; i++) { m1 += x[i]; m2 += x[i + D / 2]; }
    f[3] = m2 / (D / 2) - m1 / (D / 2);
    f[4] = f4;
    f[5] = log((e2 / 31.0 + 1e-6) / (e1 / 31.0 + 1e-6));
    f[6] = f6 / (D - 1);
    f[7] = s2 / D;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    if (N < 0) { fprintf(stderr, "bad N\n"); return 2; }
    unsigned char *wb = slurp(argv[1], &nw);
    long expect = 16 + (long)sizeof(double) * (3 * NF + 1);
    if (nw != expect || wb[0] != (unsigned char)(MAGIC & 255) || wb[1] != (unsigned char)(MAGIC >> 8 & 255) ||
        wb[2] != (unsigned char)(MAGIC >> 16 & 255) || wb[3] != (unsigned char)(MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, nf, cls;
    memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4); memcpy(&cls, wb + 12, 4);
    if (d != D || nf != NF || cls != 2) { fprintf(stderr, "bad weights header\n"); return 3; }
    const double *mu = (const double *)(wb + 16), *sd = mu + NF, *w = sd + NF, bias;
    memcpy(&bias, wb + 16 + sizeof(double) * 3 * NF, sizeof(double));
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double f[NF], s = bias;
        feats(xi, f);
        for (int j = 0; j < NF; j++) s += w[j] * (f[j] - mu[j]) / sd[j];
        out[0] = s > 0.0 ? 1 : 0;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```