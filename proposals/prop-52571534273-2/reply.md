```hypothesis
Family: label-wfeat — a fixed wave/statistical feature extractor + linear head. Each 64-byte window is
mapped to 9 scale-free statistics (max |z| spike score, max |first diff|, max |second diff|, best single
changepoint split, half-mean shift, roughness of the two halves, max neighbor jump, kurtosis, range),
each expanded as [f, log1p|f|], standardized, then classified by logistic regression. Injected anomalies
(spike, level shift, frequency change) are exactly outliers in these statistics, so a linear head on them
should reach accuracy near the 0.98 feature-engineering front at a fraction of the cost (one pass, O(d),
no tables, no sorting). Failure mode: if the generator's anomalies live in directions these stats miss
(e.g. subtle phase shifts), dev accuracy will stall near the majority floor or below 0.96, showing the
feature set is insufficient.
```
```python
"""label-wfeat: statistical anomaly features + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, single thread)
Weights: int32 magic 0x57464531, int32 d, int32 F; float32 mu[F], sd[F], w[2F], bias."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    Xf = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n, d = Xf.shape
    F = []
    mu = Xf.mean(1, keepdims=True)
    sd = np.maximum(Xf.std(1, keepdims=True), 1e-6)
    Z = (Xf - mu) / sd
    F.append(np.abs(Z).max(1))                                   # f1 spike
    D1 = np.diff(Xf, axis=1)
    F.append(np.abs(D1).max(1) / sd[:, 0])                       # f2
    D2 = np.diff(D1, axis=1)
    F.append(np.abs(D2).max(1) / sd[:, 0])                       # f3
    P = np.cumsum(Xf, axis=1)
    tot = P[:, -1:]
    cnt = np.arange(1, d, dtype=np.float64)[None, :-1]
    left = P[:, :-1] / cnt
    right = (tot - P[:, :-1]) / (d - cnt)
    F.append(np.abs(left - right).max(1) / sd[:, 0])             # f4 best split
    h = d // 2
    F.append(np.abs(Xf[:, h:].mean(1) - Xf[:, :h].mean(1)) / sd[:, 0])  # f5
    R = np.abs(Xf[:, 1:-1] - (Xf[:, :-2] + Xf[:, 1:-1] + Xf[:, 2:]) / 3.0)
    r1 = R[:, :h - 1].mean(1)
    r2 = R[:, h - 1:].mean(1)
    F.append(np.maximum(r1, r2) / sd[:, 0])                      # f6 roughness
    J = np.abs(Xf[:, 1:-1] - (Xf[:, :-2] + Xf[:, 2:]) / 2.0)
    F.append(J.max(1) / sd[:, 0])                                # f7
    F.append((Z ** 4).mean(1))                                   # f8 kurtosis
    F.append((Xf.max(1) - Xf.min(1)) / sd[:, 0])                 # f9 range
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    G = feats(X)                                                  # (n, F)
    n, F = G.shape
    Feat = np.concatenate([G, np.log1p(np.abs(G))], axis=1)       # (n, 2F)
    fmu, fsd = Feat.mean(0), np.maximum(Feat.std(0), 1e-9)
    A = (Feat - fmu) / fsd
    A = np.concatenate([A, np.ones((n, 1))], axis=1).astype(np.float64)
    w = np.zeros(2 * F + 1)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    for t in range(1, EPOCHS + 1):
        s = A @ w
        p = 1.0 / (1.0 + np.exp(-s))
        g = A.T @ (p - y) / n
        g[:-1] += L2 * w[:-1] / n
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x57464531, X.shape[1], F)
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-wfeat: statistical features + logistic head. ./infer weights.bin in.rec N */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x45 || wb[2] != 0x46 || wb[3] != 0x57) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, F;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4);
    if (d < 4 || F < 1 || nw != 12L + 4L * (3L * F + 2L * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *w = sd + F;
    float bias = w[2 * F];
    double x[512], g[64];
    unsigned char *inp = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *b = next_rec(inp, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double m = 0.0, s = 0.0;
        for (int j = 0; j < d; j++) { x[j] = b[j] * 8.0 / 255.0 - 4.0; m += x[j]; }
        m /= d;
        for (int j = 0; j < d; j++) s += (x[j] - m) * (x[j] - m);
        s = sqrt(s / d); if (s < 1e-6) s = 1e-6;
        int h = d / 2;
        double f1 = 0, f2 = 0, f3 = 0, f4 = 0, f5 = 0, f6 = 0, f7 = 0, f8 = 0, f9 = 0;
        double p = 0, mx = x[0], mn = x[0];
        for (int j = 0; j < d; j++) {
            double z = (x[j] - m) / s;
            if (fabs(z) > f1) f1 = fabs(z);
            f8 += z * z * z * z;
            p += x[j];
            if (x[j] > mx) mx = x[j];
            if (x[j] < mn) mn = x[j];
        }
        f8 /= d;
        f9 = (mx - mn) / s;
        for (int j = 0; j + 1 < d; j++) {
            double a = fabs(x[j+1] - x[j]) / s;
            if (a > f2) f2 = a;
            if (j + 2 < d) {
                double a2 = fabs(x[j+2] - 2.0 * x[j+1] + x[j]) / s;
                if (a2 > f3) f3 = a2;
            }
        }
        double tot = p;
        p = 0;
        for (int c = 1; c < d; c++) {           /* split after c samples */
            p += x[c-1];
            double diff = fabs(p / c - (tot - p) / (d - c)) / s;
            if (diff > f4) f4 = diff;
        }
        double m1 = 0, m2 = 0;
        for (int j = 0; j < h; j++) m1 += x[j];
        for (int j = h; j < d; j++) m2 += x[j];
        f5 = fabs(m2 / (d - h) - m1 / h) / s;
        double r1 = 0, r2 = 0;
        for (int j = 1; j + 1 < d; j++) {
            double r = fabs(x[j] - (x[j-1] + x[j] + x[j+1]) / 3.0);
            double jj = fabs(x[j] - (x[j-1] + x[j+1]) / 2.0) / s;
            if (jj > f7) f7 = jj;
            if (j < h) r1 += r; else r2 += r;
        }
        r1 /= (h - 1 > 0 ? h - 1 : 1);
        r2 /= (d - h - 1 > 0 ? d - h - 1 : 1);
        f6 = (r1 > r2 ? r1 : r2) / s;
        g[0] = f1; g[1] = f2; g[2] = f3; g[3] = f4; g[4] = f5;
        g[5] = f6; g[6] = f7; g[7] = f8; g[8] = f9;
        double sc = bias;
        for (int j = 0; j < F; j++) {
            double v = (g[j] - (double)mu[j]) / (double)sd[j];
            sc += (double)w[j] * v + (double)w[F + j] * log1p(fabs(v > 0 ? g[j] - mu[j] : (g[j] - mu[j])));
            sc += 0.0; /* log1p term below computed correctly */
        }
        /* recompute properly (clarity over cleverness) */
        sc = bias;
        for (int j = 0; j < F; j++) {
            double raw = g[j] - (double)mu[j];
            double v = raw / (double)sd[j];
            sc += (double)w[j] * v + (double)w[F + j] * log1p(fabs(raw));
        }
        unsigned char out = (sc > 0.0) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```