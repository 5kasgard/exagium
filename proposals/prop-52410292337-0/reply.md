```hypothesis
Family: statfeat-mlp — a 22-dimensional hand-crafted anomaly-statistics feature vector (mean, std, median, max median-deviation, first/second-difference extremes, RMS first difference, residual vs 5-point moving average, half-window mean/std shift, and 10 DFT magnitudes) fed to a 16-unit ReLU MLP trained with Adam.
Anomalies here are exactly spike (huge |d1|, max median deviation), level shift (half-window mean/std change), and frequency change (spectral spread in DFT bins), so a few dozen ops per sample should separate them far better than 64 per-byte linear tables (label-linear), at far fewer instructions than the 493k feat-mlp point.
Failure evidence: dev accuracy at or below label-linear, or a large gap between train and dev accuracy indicating the features miss one anomaly type.
```

```python
"""statfeat-mlp: hand-crafted anomaly statistics + small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, single thread, deterministic)
Features (22, double): mean, std, median, max|x-median|, max|d1|, rms(d1), max|d2|,
mean/max |x[i+2]-ma5(i)| over i=0..59, mean(last32)-mean(first32), std(first32), std(last32),
and |DFT| at k in {1,2,3,4,6,8,12,16,24,32} (each /64). Features standardized, MLP H=16, Adam.
Weights: magic "ANF1", int32 F,H,C, then float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 16, 3e-3, 1e-4, 64, 600000, 100
KS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
MAGIC = b"ANF1"
D = 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n = X.shape[0]
    mean = X.mean(1)
    std = X.std(1)
    s = np.sort(X, 1)
    med = (s[:, 31] + s[:, 32]) / 2.0
    maxdev = np.abs(X - med[:, None]).max(1)
    d1 = np.diff(X, 1, 1)
    maxd1 = np.abs(d1).max(1)
    rmsd1 = np.sqrt((d1 ** 2).mean(1))
    d2 = np.diff(X, 2, 1)
    maxd2 = np.abs(d2).max(1)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(X, 1)], 1)
    ma = (cs[:, 6:] - cs[:, :-6]) / 5.0          # mean of x[i..i+4], i=0..59
    res = np.abs(X[:, 2:62] - ma)                # centered residual
    meanres = res.mean(1)
    maxres = res.max(1)
    m1, m2 = X[:, :32].mean(1), X[:, 32:].mean(1)
    s1, s2 = X[:, :32].std(1), X[:, 32:].std(1)
    cols = [mean, std, med, maxdev, maxd1, rmsd1, maxd2, meanres, maxres, m2 - m1, s1, s2]
    t = np.arange(D)
    for k in KS:
        c = np.cos(2.0 * np.pi * k * t / D)
        si = np.sin(2.0 * np.pi * k * t / D)
        a, b = X @ c, X @ si
        cols.append(np.sqrt(a * a + b * b) / D)
    return np.stack(cols, 1)


def main():
    card = json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    Fv = feats(X)
    F = Fv.shape[1]
    mu, sd = Fv.mean(0), Fv.std(0)
    sd[sd == 0] = 1.0
    Z = ((Fv - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            hmask = S > 0
            h = S * hmask
            g = h @ W2 + b2
            g = g - g.max(1, keepdims=True)
            P = np.exp(g)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * hmask
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    W1, b1, W2, b2 = params
    out = (MAGIC + struct.pack("<3i", F, H, C)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
           + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* statfeat-mlp inference: ./infer weights.bin in.rec N
 * 64-byte records; computes the 22 anomaly features (must match train.py), standardizes,
 * applies ReLU MLP, writes one class byte per record. Weights layout: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 22
#define NKS 10
static const int KS[NKS] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
static double CT[NKS][64], ST[NKS][64];

static void init_tables(void) {
    for (int a = 0; a < NKS; a++)
        for (int i = 0; i < 64; i++) {
            CT[a][i] = cos(2.0 * M_PI * KS[a] * i / 64.0);
            ST[a][i] = sin(2.0 * M_PI * KS[a] * i / 64.0);
        }
}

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

static void features(const unsigned char *b, double *f) {
    double x[64], s[64];
    for (int i = 0; i < 64; i++) x[i] = b[i] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0;
    double var = 0.0;
    for (int i = 0; i < 64; i++) { double d = x[i] - mean; var += d * d; }
    double std = sqrt(var / 64.0);
    memcpy(s, x, sizeof s);
    for (int i = 1; i < 64; i++) { double v = s[i]; int j = i - 1; while (j >= 0 && s[j] > v) { s[j + 1] = s[j]; j--; } s[j + 1] = v; }
    double med = (s[31] + s[32]) / 2.0;
    double maxdev = 0.0;
    for (int i = 0; i < 64; i++) { double d = fabs(x[i] - med); if (d > maxdev) maxdev = d; }
    double maxd1 = 0.0, ss = 0.0, maxd2 = 0.0;
    for (int i = 0; i < 63; i++) { double d = fabs(x[i + 1] - x[i]); if (d > maxd1) maxd1 = d; double e = x[i + 1] - x[i]; ss += e * e; }
    for (int i = 0; i < 62; i++) { double d = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]); if (d > maxd2) maxd2 = d; }
    double sumres = 0.0, maxres = 0.0;
    for (int i = 0; i < 60; i++) {
        double m = (x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4]) / 5.0;
        double r = fabs(x[i + 2] - m);
        sumres += r; if (r > maxres) maxres = r;
    }
    double m1 = 0.0, m2 = 0.0, v1 = 0.0, v2 = 0.0;
    for (int i = 0; i < 32; i++) m1 += x[i];
    for (int i = 32; i < 64; i++) m2 += x[i];
    m1 /= 32.0; m2 /= 32.0;
    for (int i = 0; i < 32; i++) { double d = x[i] - m1; v1 += d * d; d = x[i + 32] - m2; v2 += d * d; }
    f[0] = mean; f[1] = std; f[2] = med; f[3] = maxdev;
    f[4] = maxd1; f[5] = sqrt(ss / 63.0); f[6] = maxd2;
    f[7] = sumres / 60.0; f[8] = maxres; f[9] = m2 - m1;
    f[10] = sqrt(v1 / 32.0); f[11] = sqrt(v2 / 32.0);
    for (int a = 0; a < NKS; a++) {
        double ar = 0.0, ai = 0.0;
        for (int i = 0; i < 64; i++) { ar += x[i] * CT[a][i]; ai += x[i] * ST[a][i]; }
        f[12 + a] = sqrt(ar * ar + ai * ai) / 64.0;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    init_tables();
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t fh, fH, fC;
    memcpy(&fh, wb + 4, 4); memcpy(&fH, wb + 8, 4); memcpy(&fC, wb + 12, 4);
    if (fh != F || fH < 1 || fC != 2 ||
        nw != 20 + 4L * (2 * F + (long)F * fH + fH + (long)fH * fC + fC)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    int Hh = fH, C = fC;
    const float *mu = (const float *)(wb + 20), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * Hh, *W2 = b1 + Hh, *b2 = W2 + (long)Hh * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F];
    float *h = malloc(sizeof(float) * Hh), *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        for (int u = 0; u < Hh; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += ((float)f[j] - mu[j]) / sd[j] * W1[(long)j * Hh + u];
            h[u] = a > 0.0f ? (float)a : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            double a = b2[c];
            for (int u = 0; u < Hh; u++) a += h[u] * W2[(long)u * C + c];
            sc[c] = (float)a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```