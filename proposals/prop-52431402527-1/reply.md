```hypothesis
Family: label-featanom — hand-crafted time-series anomaly features + a linear model (with feature squares), replacing the raw-byte lookup table.

Why: the anomalies are defined structurally (point spikes, level shifts, frequency changes), so a small set of engineered statistics — half-window mean/std gaps, max residual from a 3-tap smoother, thresholded residual counts, first-difference magnitude and zero-crossing rates split by half, lag-1 autocorrelation — should separate classes far better than a per-byte linear table, which must learn the sinusoid shape from scratch. The model stays a cheap dot product at inference, so per-item cost should be comparable to or below label-linear, with higher dev accuracy.

Falsification: if dev accuracy of featanom is <= label-linear's (majority floor ~0.895), the engineered features do not capture the injected anomaly types and the family should be dropped.
```
```python
"""label-featanom: engineered time-series anomaly features + linear classifier (with squares).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per 64-byte window (decoded x*8/255-4): mean, std, half-mean gap, half-std gap, max |resid|
from 3-tap smoother, count(|resid|>2.5sd), max|diff|, mean|diff|, half mean|diff| gap, zero-crossing
rate of diff, half zero-crossing gap, lag-1 autocorrelation. Standardized; inputs are [z, z^2].
Weights: int32 magic 0x46414C31, nf, C, d; float32 mu[nf], sd[nf], W[2*nf][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 500000, 300
MAGIC, NF = 0x46414C31, 12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = X.shape
    F = np.empty((n, NF))
    mean = X.mean(1)
    std = X.std(1)
    h = d // 2
    F[:, 0] = mean
    F[:, 1] = std
    F[:, 2] = X[:, h:].mean(1) - X[:, :h].mean(1)
    F[:, 3] = X[:, h:].std(1) - X[:, :h].std(1)
    S = np.empty_like(X)
    S[:, 1:-1] = 0.25 * X[:, :-2] + 0.5 * X[:, 1:-1] + 0.25 * X[:, 2:]
    S[:, 0] = 0.5 * X[:, 0] + 0.25 * X[:, 1]
    S[:, -1] = 0.25 * X[:, -2] + 0.5 * X[:, -1]
    a = np.abs(X - S)
    F[:, 4] = a.max(1)
    F[:, 5] = (a > 2.5 * std[:, None]).sum(1)
    d1 = np.diff(X, axis=1)
    ad = np.abs(d1)
    nd = d1.shape[1]
    h2 = nd // 2
    F[:, 6] = ad.max(1)
    F[:, 7] = ad.mean(1)
    F[:, 8] = ad[:, h2:].mean(1) - ad[:, :h2].mean(1)
    zc = lambda D: (D[:, :-1] * D[:, 1:] < 0).mean(1)
    F[:, 9] = zc(d1)
    F[:, 10] = zc(d1[:, h2:]) - zc(d1[:, :h2])
    dev = X - mean[:, None]
    num = (dev[:, :-1] * dev[:, 1:]).sum(1)
    den = (dev * dev).sum(1)
    F[:, 11] = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    Z = (F - mu) / sd
    Zin = np.concatenate([Z, Z * Z], axis=1).astype(np.float32)
    n, k = Zin.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zin[idx], y[idx]
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            for p, gr, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, NF, C, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featanom: ./infer weights.bin in.rec N
 * Recomputes the engineered features per window, standardizes, scores [z, z^2] linearly, argmax.
 * Weights: int32 magic 0x46414C31, nf, C, d; float32 mu[nf], sd[nf], W[2*nf][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x46414C31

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

static void feats(const unsigned char *xb, int d, double *F) {
    double w[512], S[512], diff[512];
    int i;
    for (i = 0; i < d; i++) w[i] = xb[i] * (8.0 / 255.0) - 4.0;
    double mean = 0.0; for (i = 0; i < d; i++) mean += w[i]; mean /= d;
    double var = 0.0; for (i = 0; i < d; i++) var += (w[i] - mean) * (w[i] - mean); var /= d;
    double std = var > 0.0 ? sqrt(var) : 0.0;
    int h = d / 2;
    double m1 = 0.0, m2 = 0.0, v1 = 0.0, v2 = 0.0;
    for (i = 0; i < h; i++) { m1 += w[i]; v1 += (w[i] - mean) * (w[i] - mean); }
    for (i = h; i < d; i++) { m2 += w[i]; v2 += (w[i] - mean) * (w[i] - mean); }
    m1 /= h; m2 /= d - h;
    double s1h = v1 / h > 0.0 ? sqrt(v1 / h) : 0.0;
    double s2h = v2 / (d - h) > 0.0 ? sqrt(v2 / (d - h)) : 0.0;
    S[0] = 0.5 * w[0] + 0.25 * w[1];
    for (i = 1; i < d - 1; i++) S[i] = 0.25 * w[i - 1] + 0.5 * w[i] + 0.25 * w[i + 1];
    S[d - 1] = 0.25 * w[d - 2] + 0.5 * w[d - 1];
    double amax = 0.0; int cnt = 0;
    for (i = 0; i < d; i++) {
        double r = fabs(w[i] - S[i]);
        if (r > amax) amax = r;
        if (r > 2.5 * std) cnt++;
    }
    int nd = d - 1;
    for (i = 0; i < nd; i++) diff[i] = w[i + 1] - w[i];
    double dmax = 0.0, dsum = 0.0;
    for (i = 0; i < nd; i++) {
        double a = fabs(diff[i]);
        if (a > dmax) dmax = a;
        dsum += a;
    }
    int h2 = nd / 2;
    double s1 = 0.0, s2 = 0.0;
    for (i = 0; i < h2; i++) s1 += fabs(diff[i]);
    for (i = h2; i < nd; i++) s2 += fabs(diff[i]);
    int zcA = 0, zc1 = 0, zc2 = 0;
    for (i = 0; i < nd - 1; i++) if (diff[i] * diff[i + 1] < 0) zcA++;
    for (i = 0; i < h2 - 1; i++) if (diff[i] * diff[i + 1] < 0) zc1++;
    for (i = h2; i < nd - 1; i++) if (diff[i] * diff[i + 1] < 0) zc2++;
    double f9 = zcA / (double)(nd - 1);
    double fz1 = h2 > 1 ? zc1 / (double)(h2 - 1) : 0.0;
    double fz2 = nd - 1 - h2 > 0 ? zc2 / (double)(nd - 1 - h2) : 0.0;
    double num = 0.0, den = 0.0;
    for (i = 0; i < d; i++) {
        double dv = w[i] - mean;
        den += dv * dv;
        if (i < d - 1) num += dv * (w[i + 1] - mean);
    }
    F[0] = mean; F[1] = std; F[2] = m2 - m1; F[3] = s2h - s1h;
    F[4] = amax; F[5] = (double)cnt; F[6] = dmax; F[7] = dsum / nd;
    F[8] = s2 / (nd - h2) - s1 / h2;
    F[9] = f9; F[10] = fz2 - fz1;
    F[11] = den > 0.0 ? num / (den > 1e-12 ? den : 1e-12) : 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2], d = hd[3];
    if (nf < 1 || nf > 64 || C < 1 || C > 256 || d < 3 || d > 512 ||
        nw != 16 + 4L * (2L * nf + 2L * nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)2 * nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double F[64], z[64];
        feats(xi, d, F);
        for (int j = 0; j < nf; j++) z[j] = (F[j] - mu[j]) / sd[j];
        int bestc = 0; double bestv = -1e300;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < nf; j++) s += z[j] * W[(long)j * C + c] + z[j] * z[j] * W[(long)(nf + j) * C + c];
            if (s > bestv) { bestv = s; bestc = c; }
        }
        best = (unsigned char)bestc;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```