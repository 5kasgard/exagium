```hypothesis
Family: label-anomalyfeat — a physical-feature logistic model. Anomaly windows here are corrupted
sinusoids, so raw per-byte linear weights (label-linear) must waste capacity learning shift-invariant
patterns sample by sample, and frequency changes (a spectral property, phase-varying across windows)
are nearly invisible to it. I compute 6 engineered features per window — max/mean absolute first
difference (spikes), mean(last16)-mean(first16) and at 32 (level shifts), log spectral energy ratio
high bins 10..31 vs low bins 1..6 of the mean-removed signal (frequency change), and max residual from
a 9-tap running median (local spikes) — plus the 64 standardized bytes, and fit a softmax logistic
model (Adam, folded so infer.c just dots raw features with stored weights). Goertzel-style dot products
with a precomputed 31x64 trig table keep infer cheap: ~70 multiply-adds per score plus ~4k table MACs,
comparable to label-linear's 64x2 table lookups. If dev accuracy does not beat label-linear (or the
engineered features do no better than its raw-bytes baseline), the spectral/shift features are not
carrying signal and the family should be dropped.
```

```python
"""Anomaly feature family for the anomaly label task: engineered sinusoid-corruption features + softmax.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (70): 64 standardized raw bytes; max|first diff|; mean|first diff|; mean(last16)-mean(first16);
mean(last32)-mean(first32); log(ratio of spectral energy bins 10..31 to bins 1..6 of the mean-removed
signal); max |x - median9| residual. Softmax logistic regression, Adam lr 3e-3, L2 1e-4, batch 64,
epochs min(100, ceil(600000/n)); feature standardization folded into the exported weights.
weights.bin: int32 magic 0x414E4D31, d, NF, C; float32 mu[d], sd[d] (per-position byte standardization);
float32 W[C][NF] (row-major over classes); float32 b[C]. infer.c dots RAW (unstandardized) features."""
import json, math, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

NF, SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 70, 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4D31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    d = np.diff(x, axis=1)
    maxd = np.abs(d).max(axis=1)
    meand = np.abs(d).mean(axis=1)
    s16 = x[:, -16:].mean(axis=1) - x[:, :16].mean(axis=1)
    s32 = x[:, -32:].mean(axis=1) - x[:, :32].mean(axis=1)
    xm = x - x.mean(axis=1, keepdims=True)
    P = np.abs(np.fft.rfft(xm, axis=1)) ** 2
    r1 = P[:, 1:7].sum(axis=1)
    r2 = P[:, 10:32].sum(axis=1)
    fr = np.log(r2 / (r1 + 1e-9) + 1e-9)
    pad = np.pad(x, ((0, 0), (4, 4)), mode="reflect")
    med = np.median(sliding_window_view(pad, 9), axis=2)
    res = np.abs(x - med).max(axis=1)
    return np.concatenate([X.astype(np.float64), np.stack([maxd, meand, s16, s32, fr, res], axis=1)], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    F = feats(X)
    mu = F[:, :d].mean(axis=0)
    sd = F[:, :d].std(axis=0)
    sd[sd == 0] = 1.0
    F[:, :d] = (F[:, :d] - mu) / sd
    fm = F.mean(axis=0)
    fs = F.std(axis=0)
    fs[fs == 0] = 1.0
    A = ((F - fm) / fs).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W = np.zeros((NF, C), np.float32)
    b = np.zeros(C, np.float32)
    state = [(np.zeros_like(W), np.zeros_like(W)), (np.zeros_like(b), np.zeros_like(b))]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            a, yy = A[idx], y[idx]
            S = a @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P = (P / len(yy)).astype(np.float32)
            gw = a.T @ P + L2 * W
            gb = P.sum(axis=0)
            t += 1
            for i, (p, g) in enumerate(zip((W, b), (gw, gb))):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    Wf = (W / fs[:, None]).astype(np.float64)
    bf = b.astype(np.float64) - (W.astype(np.float64) * (fm / fs)[:, None]).sum(axis=0)
    out = struct.pack("<4i", MAGIC, d, NF, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Wf.T.astype("<f4").tobytes() + bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Anomaly feature family: ./infer weights.bin in.rec N
 * 64-byte windows; output one byte, the argmax class (first max wins). Features are computed here
 * (standardized bytes, diff stats, level shifts, spectral ratio via trig tables, median-9 residual)
 * and scored against folded logistic weights. Format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 70
#define MAGIC 0x414E4D31

static double costab[31 * D], sintab[31 * D];

static void init_tables(void) {
    for (int k = 1; k <= 31; k++)
        for (int t = 0; t < D; t++) {
            double a = 2.0 * M_PI * (double)k * (double)t / (double)D;
            costab[(k - 1) * D + t] = cos(a);
            sintab[(k - 1) * D + t] = sin(a);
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double feat[NF];

static void compute_features(const unsigned char *xb, const float *mu, const float *sd) {
    double x[D];
    for (int j = 0; j < D; j++) {
        x[j] = (double)xb[j] * 8.0 / 255.0 - 4.0;
        feat[j] = ((double)xb[j] - (double)mu[j]) / (double)sd[j];
    }
    double maxd = 0.0, meand = 0.0;
    for (int j = 0; j + 1 < D; j++) {
        double a = fabs(x[j + 1] - x[j]);
        if (a > maxd) maxd = a;
        meand += a;
    }
    meand /= (double)(D - 1);
    double s16 = 0.0, s16b = 0.0, s32 = 0.0, s32b = 0.0, mean = 0.0;
    for (int j = 0; j < D; j++) {
        mean += x[j];
        if (j < 16) s16b += x[j];
        else if (j >= D - 16) s16 += x[j];
        if (j < 32) s32b += x[j];
        else s32 += x[j];
    }
    mean /= (double)D;
    feat[D] = maxd;
    feat[D + 1] = meand;
    feat[D + 2] = s16 / 16.0 - s16b / 16.0;
    feat[D + 3] = s32 / 32.0 - s32b / 32.0;
    double r1 = 0.0, r2 = 0.0;
    for (int k = 1; k <= 31; k++) {
        double re = 0.0, im = 0.0;
        const double *ct = costab + (k - 1) * D, *st = sintab + (k - 1) * D;
        for (int t = 0; t < D; t++) {
            double v = x[t] - mean;
            re += v * ct[t];
            im -= v * st[t];
        }
        double p = re * re + im * im;
        if (k <= 6) r1 += p;
        if (k >= 10) r2 += p;
    }
    feat[D + 4] = log(r2 / (r1 + 1e-9) + 1e-9);
    double maxres = 0.0;
    for (int t = 0; t < D; t++) {
        double w[9];
        for (int o = 0; o < 9; o++) {
            int u = t + o - 4;
            if (u < 0) u = 0;
            if (u > D - 1) u = D - 1;
            w[o] = x[u];
        }
        for (int a = 1; a < 9; a++) {
            double v = w[a];
            int b = a - 1;
            while (b >= 0 && w[b] > v) { w[b + 1] = w[b]; b--; }
            w[b + 1] = v;
        }
        double r = fabs(x[t] - w[4]);
        if (r > maxres) maxres = r;
    }
    feat[D + 5] = maxres;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nfe = hd[2], C = hd[3];
    if (d != D || nfe != NF || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * D + (long)C * NF + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    init_tables();
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + D;
    const float *W = sd + D;
    const float *b = W + (long)C * NF;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double s[256];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, mu, sd);
        for (int c = 0; c < C; c++) {
            const float *wc = W + (long)c * NF;
            double acc = (double)b[c];
            for (int j = 0; j < NF; j++) acc += feat[j] * (double)wc[j];
            s[c] = acc;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```