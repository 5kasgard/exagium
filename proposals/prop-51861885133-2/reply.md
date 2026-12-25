```hypothesis
Family: label-resid — a linear classifier over hand-crafted residual/spectral features of the 64-sample window, not raw bytes.
Why: the anomalies are physically structured. A spike is a huge second-difference/median-residual outlier; a level shift is a
first-vs-second-half mean offset plus one large first difference; a frequency change changes high-frequency residual energy and
the half-window spectrum. Raw-byte linear models must learn these operators from data with few positives (~9.5%); giving them
precomputed means a low-capacity linear head should generalize better on 4000 examples while inference stays cheap (a few
thousand flops + ~2k trig calls per item, no tables). Features: decoded samples v, first differences d1, center residuals
r[j]=v[j]-(v[j-1]+v[j+1])/2, 11 window stats (std, split means, |r| stats, lag-1 autocorr, |d1|/|d2| energy), and 8-bin DFT
magnitudes for full window plus first-half minus second-half spectra. Standardized, then softmax trained with Adam.
Falsification: if dev accuracy of label-resid is <= label-linear's dev accuracy (or the reproduce gate fails), the engineered
features are not capturing the injected anomaly types and the family should be dropped.
```

```python
"""Residual/spectral-feature linear family ("label-resid") for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each d-byte record (d even, d >= 4) is decoded to samples v = b*(8/255) - 4, then mapped to a fixed feature vector:
  v (d), center residual r (d), first difference d1 (d), 11 window stats, KMAX=8 full-window DFT magnitudes,
  KMAX first-half minus second-half DFT magnitudes  =>  F = 3d + 11 + 16 features.
Features are standardized with training mean/std (std clamped at 1e-6), then a linear softmax head is trained with
Adam (lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(300000/n))).
Weights format: int32 magic 0x31534452, d, F, C; float32 mu[F], sd[F], W[F][C], b[C] (all little-endian)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 300000, 100
MAGIC, KMAX = 0x31534452, 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    v = X.astype(np.float32) * np.float32(8.0 / 255.0) - np.float32(4.0)
    r = np.empty((n, d), np.float32)
    r[:, 0] = v[:, 0] - v[:, 1]
    r[:, 1:-1] = v[:, 1:-1] - np.float32(0.5) * (v[:, :-2] + v[:, 2:])
    r[:, -1] = v[:, -1] - v[:, -2]
    d1 = np.zeros((n, d), np.float32)
    d1[:, :-1] = v[:, 1:] - v[:, :-1]
    d2 = np.zeros((n, d), np.float32)
    d2[:, :-2] = (v[:, 2:] - np.float32(2.0) * v[:, 1:-1]) + v[:, :-2]
    m = v.mean(1, keepdims=True)
    cen = v - m
    den = (cen * cen).sum(1)
    num = (cen[:, :-1] * cen[:, 1:]).sum(1)
    ac = np.where(den > 0, num / np.maximum(den, 1e-30), 0.0).astype(np.float32)

    def mags(u, L):
        j = np.arange(L, dtype=np.float64)
        out = []
        for k in range(1, KMAX + 1):
            a = -2.0 * math.pi * k * j / L
            c = np.cos(a).astype(np.float32)
            s = np.sin(a).astype(np.float32)
            re = (u * c).sum(1)
            im = (u * s).sum(1)
            out.append(np.sqrt(re * re + im * im))
        return np.stack(out, 1)

    sp = mags(v, d)
    hf = mags(v[:, :d // 2], d // 2) - mags(v[:, d // 2:], d // 2)
    stats = np.stack([
        v.mean(1), v.std(1),
        np.abs(r).mean(1), np.abs(r).max(1), (r * r).sum(1),
        v[:, :d // 2].mean(1) - v[:, d // 2:].mean(1),
        np.abs(d1).mean(1), (d1 * d1).sum(1),
        v[:, -d // 4:].mean(1) - v[:, :d // 4].mean(1),
        ac, np.abs(d2).mean(1),
    ], 1)
    return np.concatenate([v, r, d1, stats, sp, hf], 1).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    n, fdim = F.shape
    mu = F.mean(0).astype(np.float32)
    sd = np.maximum(F.std(0), 1e-6).astype(np.float32)
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W = np.zeros((fdim, C), np.float32)
    b = np.zeros(C, np.float32)
    state = [(np.zeros_like(W), np.zeros_like(W)), (np.zeros_like(b), np.zeros_like(b))]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            for i, (p, gr) in enumerate(zip([W, b], [gW, gb])):
                mst, vst = state[i]
                mst *= 0.9; mst += 0.1 * gr
                vst *= 0.999; vst += 0.001 * gr * gr
                p -= LR * (mst / (1 - 0.9 ** t)) / (np.sqrt(vst / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, fdim, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Residual/spectral-feature linear family: ./infer weights.bin in.rec N
 * Recomputes the same features as train.py (see there for the definition and weights format),
 * standardizes, applies the linear head, writes one argmax class byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KMAX 8
#define NSTAT (11 + 2 * KMAX)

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

static void dft_mags(const float *v, int off, int L, float *out) {
    for (int k = 1; k <= KMAX; k++) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j < L; j++) {
            double a = -2.0 * M_PI * (double)k * (double)j / (double)L;
            re += (double)v[off + j] * cos(a);
            im += (double)v[off + j] * sin(a);
        }
        out[k - 1] = (float)sqrt(re * re + im * im);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31534452) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 4 || d % 2 != 0 || F != 3 * d + NSTAT || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F, *W = sd + F, *b2 = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v = malloc(sizeof(float) * d), *r = malloc(sizeof(float) * d);
    float *d1 = malloc(sizeof(float) * d), *d2 = malloc(sizeof(float) * d);
    float *feat = malloc(sizeof(float) * F), *sp = malloc(sizeof(float) * KMAX);
    float *sp1 = malloc(sizeof(float) * KMAX), *sp2 = malloc(sizeof(float) * KMAX);
    float *s = malloc(sizeof(float) * C);
    int half = d / 2, quart = d / 4;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) v[j] = (float)xi[j] * (8.0f / 255.0f) - 4.0f;
        r[0] = v[0] - v[1];
        for (int j = 1; j < d - 1; j++) r[j] = v[j] - 0.5f * (v[j - 1] + v[j + 1]);
        r[d - 1] = v[d - 1] - v[d - 2];
        for (int j = 0; j < d - 1; j++) d1[j] = v[j + 1] - v[j];
        d1[d - 1] = 0.0f;
        for (int j = 0; j < d - 2; j++) d2[j] = (v[j + 2] - 2.0f * v[j + 1]) + v[j];
        d2[d - 2] = 0.0f; d2[d - 1] = 0.0f;
        double m = 0.0;
        for (int j = 0; j < d; j++) m += v[j];
        m /= (double)d;
        double den = 0.0, num = 0.0, var = 0.0;
        for (int j = 0; j < d; j++) { double c = v[j] - m; var += c * c; den += c * c; }
        for (int j = 0; j < d - 1; j++) { double a = v[j] - m, b = v[j + 1] - m; num += a * b; }
        var /= (double)d;
        double mrabs = 0.0, mrmax = 0.0, mrr2 = 0.0;
        for (int j = 0; j < d; j++) {
            double a = fabs((double)r[j]);
            mrabs += a; if (a > mrmax) mrmax = a; mrr2 += (double)r[j] * r[j];
        }
        mrabs /= (double)d; mrr2 /= 1.0;
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < half; j++) { m1 += v[j]; m2 += v[half + j]; }
        m1 /= (double)half; m2 /= (double)half;
        double q1 = 0.0, q4 = 0.0;
        for (int j = 0; j < quart; j++) { q1 += v[j]; q4 += v[d - quart + j]; }
        q1 /= (double)quart; q4 /= (double)quart;
        double mad1 = 0.0, md1sq = 0.0;
        for (int j = 0; j < d - 1; j++) { mad1 += fabs((double)d1[j]); md1sq += (double)d1[j] * d1[j]; }
        mad1 /= (double)(d - 1);
        double mad2 = 0.0;
        for (int j = 0; j < d - 2; j++) mad2 += fabs((double)d2[j]);
        mad2 /= (double)(d - 2);
        float *st = feat + 3 * d;
        st[0] = (float)m; st[1] = (float)sqrt(var);
        st[2] = (float)mrabs; st[3] = (float)mrmax; st[4] = (float)mrr2;
        st[5] = (float)(m1 - m2);
        st[6] = (float)mad1; st[7] = (float)md1sq;
        st[8] = (float)(q4 - q1);
        st[9] = den > 0.0 ? (float)(num / den) : 0.0f;
        st[10] = (float)mad2;
        dft_mags(v, 0, d, sp);
        dft_mags(v, 0, half, sp1);
        dft_mags(v, half, half, sp2);
        for (int j = 0; j < KMAX; j++) { st[11 + j] = sp[j]; st[11 + KMAX + j] = sp1[j] - sp2[j]; }
        for (int c = 0; c < C; c++) {
            double acc = (double)b2[c];
            for (int j = 0; j < F; j++)
                acc += (double)((feat[j] - mu[j]) / sd[j]) * (double)W[(long)j * C + c];
            s[c] = (float)acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```