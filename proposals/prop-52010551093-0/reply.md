```hypothesis
Family: handfeat-mlp — a per-window feature extractor (mean, std, min/max, mean/max absolute first differences, median, max deviation from median, half-window level shift, CUSUM statistic, and 12 Goertzel/DFT magnitudes normalized by noise sd) decoded from the quantized bytes, standardized, then fed to a small ReLU MLP trained in numpy. Rationale: the anomalies are defined by statistical/spectral events (spike, level shift, frequency change), so hand features target exactly the three injection types; the accuracy-cost front shows feature families (anomfeat 0.9750 at 8789, feat-mlp 0.9860) dominate raw-byte models, and a 23->16->2 MLP is far cheaper than feat-mlp's 493k instr/item. Failure mode: if dev accuracy stays near the 0.9595 label-linear point or below 0.975, the features miss the injected anomaly modes.
```
```python
"""handfeat-mlp: hand-crafted statistical/spectral features per 64-byte window + small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 7, numpy only)
Weights: int32 magic 0x48465831, d, F, H, C; float32 mu[F], inv[F], W1[F*H], b1[H], W2[H*C], b2[C].
Features (on decoded x = b*8/255 - 4): mean, sd, min, max, mean|x|, mean|dx|, max|dx|, median,
max|x-median|, mean(x[32:])-mean(x[:32]), max|cumsum(x-mean)|/(sd*8), then 12 DFT magnitudes
(k=1..12 cycles/window) normalized by (32*sd)."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, EPOCHS, POSW = 7, 16, 0.01, 1e-3, 64, 200, 2.0
MAGIC, NF, D = 0x48465831, 23, 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    t = np.arange(D, dtype=np.float64)
    ang = 2.0 * math.pi * np.outer(np.arange(1, 13), t) / D
    COS, SIN = np.cos(ang), np.sin(ang)
    m = X.mean(1)
    sd = X.std(1) + 1e-9
    d = np.diff(X, axis=1)
    srt = np.sort(X, axis=1)
    med = (srt[:, 31] + srt[:, 32]) * 0.5
    cs = np.cumsum(X - m[:, None], axis=1)
    re, im = X @ COS.T, X @ SIN.T
    mag = np.sqrt(re * re + im * im) / (32.0 * sd)[:, None]
    return np.column_stack([
        m, sd, X.min(1), X.max(1), np.abs(X).mean(1),
        np.abs(d).mean(1), np.abs(d).max(1), med,
        np.abs(X - med[:, None]).max(1),
        X[:, 32:].mean(1) - X[:, :32].mean(1),
        np.abs(cs).max(1) / (sd * math.sqrt(D)),
        mag,
    ])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == D
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    xd = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = features(xd)
    mu, s = F.mean(0), F.std(0)
    s[s < 1e-9] = 1.0
    Z = ((F - mu) / s).astype(np.float64)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NF, H)) * math.sqrt(6.0 / NF)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    w = np.where(y == 1, POSW, 1.0)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy, ww = Z[idx], y[idx], w[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0.0)
            S = h @ W2 + b2
            S = S - S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P * ww[:, None]) / ww.sum()
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, NF, H)
    out += mu.astype("<f4").tobytes()
    out += (1.0 / s).astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* handfeat-mlp: ./infer weights.bin in.rec N
 * Features computed in C mirror train.py; output one byte, argmax class (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF_MAX 64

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

static void feat(const unsigned char *b, double *f) {
    double x[D], srt[D], m = 0.0, v = 0.0, sd, med, aa = 0.0, mad = 0.0, mxd = 0.0;
    double mxdev = 0.0, lvl, cus = 0.0, cs = 0.0, mx = 0.0, mn = 0.0;
    int i, k;
    for (i = 0; i < D; i++) { x[i] = b[i] * (8.0 / 255.0) - 4.0; m += x[i]; }
    m /= D;
    for (i = 0; i < D; i++) v += (x[i] - m) * (x[i] - m);
    sd = sqrt(v / D) + 1e-9;
    mn = mx = x[0];
    for (i = 0; i < D; i++) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        aa += fabs(x[i]);
        srt[i] = x[i];
    }
    aa /= D;
    for (i = 1; i < D; i++) {
        double dd = fabs(x[i] - x[i - 1]);
        mad += dd;
        if (dd > mxd) mxd = dd;
    }
    mad /= (D - 1);
    for (i = 1; i < D; i++) { /* insertion sort */
        double key = srt[i]; int j = i - 1;
        while (j >= 0 && srt[j] > key) { srt[j + 1] = srt[j]; j--; }
        srt[j + 1] = key;
    }
    med = 0.5 * (srt[31] + srt[32]);
    for (i = 0; i < D; i++) { double e = fabs(x[i] - med); if (e > mxdev) mxdev = e; }
    double m1 = 0.0, m2 = 0.0;
    for (i = 0; i < 32; i++) { m1 += x[i]; m2 += x[i + 32]; }
    lvl = m2 / 32.0 - m1 / 32.0;
    for (i = 0; i < D; i++) { cs += x[i] - m; if (fabs(cs) > cus) cus = fabs(cs); }
    cus /= sd * sqrt((double)D);
    f[0] = m; f[1] = sd; f[2] = mn; f[3] = mx; f[4] = aa;
    f[5] = mad; f[6] = mxd; f[7] = med; f[8] = mxdev; f[9] = lvl; f[10] = cus;
    for (k = 1; k <= 12; k++) {
        double re = 0.0, im = 0.0, ang;
        for (i = 0; i < D; i++) {
            ang = 2.0 * M_PI * k * i / D;
            re += x[i] * cos(ang);
            im += x[i] * sin(ang);
        }
        f[10 + k] = sqrt(re * re + im * im) / (32.0 * sd);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x48465831) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = 2;
    if (d != D || F < 1 || F > NF_MAX || H < 1 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *inv = mu + F;
    const float *W1 = inv + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF_MAX], h[256], s[2];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feat(xi, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += ((double)f[j] - mu[j]) * inv[j] * W1[(long)j * H + u];
            h[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            s[c] = b2[c];
            for (int u = 0; u < H; u++) s[c] += h[u] * W2[(long)u * C + c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```