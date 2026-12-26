```hypothesis
Family: label-feat-logreg — hand-crafted time-series anomaly features (mean/std/range, first/second difference stats, linear-detrend residuals, max deviation from a rolling 5-sample mean, skew/kurtosis, half-window mean/std shift, 64-point DFT magnitudes at bins 1..8 with a high/low-bin ratio, and 32-point half-window spectra to detect frequency changes, plus a 3-sigma jump counter) fed to a softmax logistic regression.
Why: the anomalies are spike (+8sd), level shift (+6sd), and frequency change on smooth sinusoids; per-byte ordinal tables (label-linear) see no temporal context, while these features make each anomaly type almost linearly separable. A 33-dim logistic model also runs far cheaper per item than any table over 64 bytes.
Failure signature: if dev accuracy of the feature model is at or below label-linear's, the injected anomalies are not captured by these statistics and the family should be dropped.
```

```python
"""Feature-based logistic regression for the anomaly task (label-feat-logreg).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each 64-byte window is mapped to 33 deterministic time-series/spectral features, z-scored with training
statistics, and classified by softmax logistic regression (Adam). The standardization is folded into the
exported weights so infer.c just computes a 33-feature dot product.
Weights format: int32 magic 0x46454131, int32 D=33, int32 C; float32 W[D][C] (feature-major), float32 b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.05, 1e-3, 64, 800000, 300
MAGIC = 0x46454131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feat(B):
    x = B.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    f = np.empty((n, 33))
    mu = x.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True)
    sds = np.where(sd < 1e-12, 1.0, sd)
    z = (x - mu) / sds
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    f[:, 0] = mu[:, 0]
    f[:, 1] = sd[:, 0]
    f[:, 2] = x.max(1) - x.min(1)
    f[:, 3] = np.abs(d1).mean(1)
    f[:, 4] = np.abs(d1).max(1)
    f[:, 5] = np.abs(d2).mean(1)
    f[:, 6] = np.abs(d2).max(1)
    t = np.arange(64.0)
    tc = t - t.mean()
    denom = (tc * tc).sum()
    slope = (x * tc).sum(1) / denom
    r = x - mu - slope[:, None] * tc
    f[:, 7] = r.std(1)
    f[:, 8] = np.abs(r).max(1)
    idx = np.clip(np.arange(64)[:, None] + np.arange(-2, 3)[None, :], 0, 63)
    rm = x[:, idx].mean(2)
    f[:, 9] = np.abs(x - rm).max(1)
    f[:, 10] = (z ** 3).mean(1)
    f[:, 11] = (z ** 4).mean(1)
    f[:, 12] = np.abs(x[:, 32:].mean(1) - x[:, :32].mean(1))
    f[:, 13] = np.abs(x[:, 32:].std(1) - x[:, :32].std(1))
    ang = 2.0 * math.pi * np.outer(np.arange(64), np.arange(1, 9)) / 64.0
    m = np.sqrt((x @ np.cos(ang)) ** 2 + (x @ np.sin(ang)) ** 2)
    f[:, 14:22] = m
    f[:, 22] = m[:, 1:].max(1) / (m[:, 0] + 1e-9)
    ang2 = 2.0 * math.pi * np.outer(np.arange(32), np.arange(1, 5)) / 32.0
    for a, col in ((0, 23), (32, 27)):
        ck = x[:, a:a + 32] @ np.cos(ang2)
        sk = x[:, a:a + 32] @ np.sin(ang2)
        f[:, col:col + 4] = np.sqrt(ck * ck + sk * sk)
    f[:, 31] = d1.mean(1)
    s1 = d1.std(1)
    s1 = np.where(s1 < 1e-12, 1.0, s1)
    f[:, 32] = (np.abs(d1) > 3.0 * s1[:, None]).sum(1).astype(np.float64)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feat(X)
    n, D = F.shape
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = (F - mu) / sd
    rng = np.random.default_rng(SEED)
    W = np.zeros((D, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zb, yb = Z[idx], Y[idx]
            S = zb @ W + b
            S = S - S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            G = (P - yb) / len(idx)
            gW = Z[idx].T @ G + L2 * W
            gb = G.sum(0)
            t += 1
            c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
            mW = 0.9 * mW + 0.1 * gW
            vW = 0.999 * vW + 0.001 * gW * gW
            W -= LR * (mW / c1) / (np.sqrt(vW / c2) + 1e-8)
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            b -= LR * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)
    Wf = (W / sd[:, None]).astype(np.float64)
    bf = (b - (mu / sd) @ W).astype(np.float64)
    out = struct.pack("<3i", MAGIC, D, C) + Wf.astype("<f4").tobytes() + bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-logreg inference: ./infer weights.bin in.rec N
 * Recomputes the 33 deterministic features in double, then argmax of a linear score per class.
 * Weights format (see train.py): int32 magic 0x46454131, int32 D, int32 C; float32 W[D][C]; float32 b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 33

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

static double x[64], f[D];

static void features(void) {
    double mu = 0.0, sd = 0.0;
    for (int i = 0; i < 64; i++) {
        x[i] = (double)x[i] * (8.0 / 255.0) - 4.0;
        mu += x[i];
    }
    mu /= 64.0;
    for (int i = 0; i < 64; i++) { double d = x[i] - mu; sd += d * d; }
    sd = sqrt(sd / 64.0);
    double isd = sd < 1e-12 ? 0.0 : 1.0 / sd;
    double d1[63], d2[62];
    double a1 = 0, mx1 = 0, a2 = 0, mx2 = 0, drift = 0, s1 = 0;
    for (int i = 0; i < 63; i++) {
        d1[i] = x[i + 1] - x[i];
        double v = fabs(d1[i]); a1 += v; if (v > mx1) mx1 = v;
        drift += d1[i]; s1 += d1[i] * d1[i];
    }
    for (int i = 0; i < 62; i++) {
        d2[i] = x[i + 2] - 2.0 * x[i + 1] + x[i];
        double v = fabs(d2[i]); a2 += v; if (v > mx2) mx2 = v;
    }
    f[0] = mu; f[1] = sd;
    double mn = x[0], mx = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    f[2] = mx - mn;
    f[3] = a1 / 63.0; f[4] = mx1;
    f[5] = a2 / 62.0; f[6] = mx2;
    double tc = 31.5, denom = 0.0, cov = 0.0;
    for (int i = 0; i < 64; i++) { double dt = i - tc; denom += dt * dt; cov += (x[i] - mu) * dt; }
    double slope = cov / denom, rstd = 0.0, rmax = 0.0, sk = 0.0, ku = 0.0;
    for (int i = 0; i < 64; i++) {
        double r = x[i] - mu - slope * (i - tc);
        rstd += r * r;
        if (fabs(r) > rmax) rmax = fabs(r);
        double zz = (x[i] - mu) * isd;
        sk += zz * zz * zz; ku += zz * zz * zz * zz;
    }
    f[7] = sqrt(rstd / 64.0); f[8] = rmax;
    f[9] = 0.0;
    for (int i = 0; i < 64; i++) {
        double s = 0.0;
        for (int j = -2; j <= 2; j++) {
            int q = i + j; if (q < 0) q = 0; if (q > 63) q = 63;
            s += x[q];
        }
        double dev = fabs(x[i] - s / 5.0);
        if (dev > f[9]) f[9] = dev;
    }
    f[10] = sk / 64.0; f[11] = ku / 64.0;
    double m1a = 0, m1b = 0, s1a = 0, s1b = 0;
    for (int i = 0; i < 32; i++) { m1a += x[i]; s1a += x[i] * x[i]; m1b += x[i + 32]; s1b += x[i + 32] * x[i + 32]; }
    m1a /= 32.0; m1b /= 32.0;
    double va = s1a / 32.0 - m1a * m1a, vb = s1b / 32.0 - m1b * m1b;
    f[12] = fabs(m1b - m1a);
    f[13] = fabs(sqrt(vb < 0 ? 0 : vb) - sqrt(va < 0 ? 0 : va));
    double m[8];
    for (int k = 1; k <= 8; k++) {
        double re = 0, im = 0;
        for (int i = 0; i < 64; i++) {
            double a = 2.0 * M_PI * k * i / 64.0;
            re += x[i] * cos(a); im += x[i] * sin(a);
        }
        m[k - 1] = sqrt(re * re + im * im);
    }
    for (int k = 0; k < 8; k++) f[14 + k] = m[k];
    double mmax = m[1];
    for (int k = 2; k < 8; k++) if (m[k] > mmax) mmax = m[k];
    f[22] = mmax / (m[0] + 1e-9);
    for (int half = 0; half < 2; half++) {
        int base = half * 32;
        for (int k = 1; k <= 4; k++) {
            double re = 0, im = 0;
            for (int i = 0; i < 32; i++) {
                double a = 2.0 * M_PI * k * i / 32.0;
                re += x[base + i] * cos(a); im += x[base + i] * sin(a);
            }
            f[23 + half * 4 + (k - 1)] = sqrt(re * re + im * im);
        }
    }
    f[31] = drift / 63.0;
    double vd = s1 / 63.0 - f[31] * f[31];
    double sd1 = sqrt(vd < 0 ? 0 : vd);
    int cnt = 0;
    for (int i = 0; i < 63; i++) if (fabs(d1[i]) > 3.0 * sd1) cnt++;
    f[32] = (double)cnt;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || (wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24) != 0x46454131) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t Dw = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    if (Dw != D || C < 1 || C > 256 || nw != 12L + 4L * ((long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(wb + 12), *b = W + (long)D * C;
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) x[j] = xi[j];
        features();
        double best = 0.0; unsigned char bi = 0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < D; j++) s += f[j] * W[(long)j * C + c];
            if (c == 0 || s > best) { best = s; bi = (unsigned char)c; }
        }
        unsigned char h[5] = {1, 0, 0, 0, bi};
        fwrite(h, 1, 5, stdout);
    }
    return 0;
}
```