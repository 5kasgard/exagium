```hypothesis
Family: label-sigfeat — a small handcrafted signal-feature logistic regression for the anomaly task. The three injected anomaly types (spike, level shift, frequency change) are each captured by cheap deterministic features of the 64-byte window: max/mean absolute first difference and a large-diff counter (spikes), first-half vs second-half mean and log std-ratio (level shifts), and lag-1 autocorrelation of each half plus high-frequency energy and least-squares slope (frequency changes). Thirteen features, standardized on train, softmax logistic regression trained by deterministic full-batch Adam with mild positive-class weighting for the 10% imbalance. Unlike byte-table linear models, these features are translation-robust and directly align with the generative anomalies, so dev accuracy should clearly exceed label-linear/majority (~90%); if it does not beat label-linear on dev, or costs more per item without an accuracy gain, the family fails.
```
```python
"""label-sigfeat: handcrafted signal features + softmax logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
13 features per 64-byte window (mean, std, min, max, max|diff|, mean|diff|, big-diff count, half-mean
gap, log half-std ratio, lag-1 autocorr of each half, high-freq energy, LSQ slope), standardized on
train, full-batch Adam with positive-class weighting. Weights file: int32 magic 0x53474631, nf, C, 0;
float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, STEPS = 1, 0.05, 1e-4, 4000
NF = 13


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def lag1(h):
    c = h - h.mean()
    return float((c[1:] * c[:-1]).sum() / ((c * c).sum() + 1e-12))


def feats(x):
    d1 = np.diff(x)
    h1, h2 = x[:len(x) // 2], x[len(x) // 2:]
    s1, s2 = h1.std(), h2.std()
    t = np.arange(len(x), dtype=np.float64) - (len(x) - 1) / 2.0
    return np.array([
        x.mean(), x.std() + 1e-12, x.min(), x.max(),
        np.abs(d1).max() if len(d1) else 0.0,
        np.abs(d1).mean() if len(d1) else 0.0,
        float((np.abs(d1) > 40).sum()),
        h2.mean() - h1.mean(),
        math.log((s2 + 1e-9) / (s1 + 1e-9)),
        lag1(h1), lag1(h2),
        (d1 * d1).mean() if len(d1) else 0.0,
        float((t * x).sum() / (t * t).sum()),
    ], dtype=np.float64)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = np.stack([feats(row.astype(np.float64)) for row in X])
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n, nf = Z.shape
    n0, n1 = (y == 0).sum(), (y == 1).sum()
    alpha = math.sqrt(n0 / max(n1, 1))
    w = np.where(y == 1, alpha, 1.0)
    rng = np.random.default_rng(SEED)
    P = np.zeros((nf + 1, C), dtype=np.float64)
    m = np.zeros_like(P); v = np.zeros_like(P)
    Zb = np.concatenate([Z, np.ones((n, 1))], axis=1)
    for t in range(1, STEPS + 1):
        S = Zb @ P
        S -= S.max(axis=1, keepdims=True)
        E = np.exp(S); E /= E.sum(axis=1, keepdims=True)
        E[np.arange(n), y] -= 1.0
        G = (Zb.T @ (E * w[:, None])) / w.sum()
        G[-1, :] += L2 * P[-1, :]
        m = 0.9 * m + 0.1 * G
        v = 0.999 * v + 0.001 * G * G
        P -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    W = P[:nf].astype(np.float32)
    b = P[nf].astype(np.float32)
    out = struct.pack("<4i", 0x53474631, nf, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Recomputes the 13 signal features per 64-byte record, standardizes, argmax over C classes.
 * Format: int32 magic 0x53474631, nf, C, 0; float32 mu[nf], sd[nf], W[nf][C], b[C]. */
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

static double lag1(const double *h, int m) {
    double mu = 0.0;
    for (int i = 0; i < m; i++) mu += h[i];
    mu /= m;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < m; i++) den += (h[i] - mu) * (h[i] - mu);
    for (int i = 1; i < m; i++) num += (h[i] - mu) * (h[i - 1] - mu);
    return num / (den + 1e-12);
}

static void feats(const unsigned char *xb, int d, double *f) {
    double x[64];
    for (int i = 0; i < d && i < 64; i++) x[i] = (double)xb[i];
    int h = d / 2, nd = d - 1;
    double mean = 0.0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    double var = 0.0, mn = x[0], mx = x[0];
    for (int i = 0; i < d; i++) {
        var += (x[i] - mean) * (x[i] - mean);
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    double std = sqrt(var / d);
    double mxd = 0.0, mad = 0.0, hfe = 0.0, h1m = 0.0, h2m = 0.0, h1v = 0.0, h2v = 0.0;
    double big = 0.0;
    for (int i = 0; i < nd; i++) {
        double di = x[i + 1] - x[i], a = fabs(di);
        if (a > mxd) mxd = a;
        mad += a; hfe += di * di;
        if (a > 40.0) big += 1.0;
    }
    mad /= nd; hfe /= nd;
    for (int i = 0; i < h; i++) h1m += x[i];
    h1m /= h;
    for (int i = h; i < d; i++) h2m += x[i];
    h2m /= (d - h);
    for (int i = 0; i < h; i++) h1v += (x[i] - h1m) * (x[i] - h1m);
    h1v /= h;
    for (int i = h; i < d; i++) h2v += (x[i] - h2m) * (x[i] - h2m);
    h2v /= (d - h);
    double slope = 0.0, tt = 0.0;
    for (int i = 0; i < d; i++) { double t = (double)i - (d - 1) / 2.0; slope += t * x[i]; tt += t * t; }
    slope /= tt;
    f[0] = mean;
    f[1] = std + 1e-12;
    f[2] = mn;
    f[3] = mx;
    f[4] = nd ? mxd : 0.0;
    f[5] = nd ? mad : 0.0;
    f[6] = big;
    f[7] = h2m - h1m;
    f[8] = log((sqrt(h2v) + 1e-9) / (sqrt(h1v) + 1e-9));
    f[9] = lag1(x, h);
    f[10] = lag1(x + h, d - h);
    f[11] = nd ? hfe : 0.0;
    f[12] = slope;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53474631) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2];
    if (nf != 13 || C != 2 || nw != 16 + 4L * (nf + nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[13], s[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        feats(xi, 64, f);
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < nf; j++) {
            double z = (f[j] - (double)mu[j]) / (double)sd[j];
            s[0] += z * (double)W[(long)j * C];
            s[1] += z * (double)W[(long)j * C + 1];
        }
        unsigned char best = s[1] > s[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```