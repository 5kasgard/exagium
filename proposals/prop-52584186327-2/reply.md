```hypothesis
Family: label-anfeat — handcrafted time-series anomaly features + multinomial logistic regression.
The three anomaly types have direct, cheap statistics: spikes appear in a second-difference max, level
shifts in |16-sample chunk means vs global mean|, frequency changes in a small DFT magnitude profile
(k=1..8 cycles/window) and zero-crossing rate. A linear model on ~20 such features should separate the
classes far better than 64 per-byte z-scored tables (label-linear), which must learn these statistics
itself. Everything is deterministic (zero init, full-batch Adam, fixed iterations) so byte-identical
retraining is trivial. Cost: ~20 features over 64 bytes per item, comparable to label-linear's table
lookups. Failure mode: if dev accuracy is <= label-linear's or not far above the 0.895 majority floor,
the DFT/shift/spike statistics do not capture the injected anomalies and the family should be dropped.
```

```python
"""label-anfeat: handcrafted anomaly features + logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed-free full-batch Adam)
Features (decoded v = (b-127.5)*8/255): global mean, std, 4 chunk(16) means, max |chunk-global|,
max |v - neighbour mean| (spike), mean|diff|, max|diff|, zero-crossing rate, log DFT magnitudes
k=1..8 cycles/window, log(max/median mag), log(max mag). Weights file: int32 magic 0x41464531, K, C;
float32 mu[K], sd[K], W[K][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x41464531
LR, L2, ITERS = 0.05, 1e-4, 1500


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = (X.astype(np.float64) - 127.5) * (8.0 / 255.0)
    n, d = v.shape
    gmean = v.mean(1, keepdims=True)
    cmean = v.reshape(n, 4, d // 4).mean(2)
    shift = np.abs(cmean - gmean).max(1)
    prev = np.concatenate([v[:, :1], v[:, :-1]], 1)
    nxt = np.concatenate([v[:, 1:], v[:, -1:]], 1)
    spike = np.abs(v - (prev + nxt) / 2.0).max(1)
    dif = np.abs(np.diff(v, axis=1))
    zc = (np.diff(np.signbit(v - gmean), axis=1) != 0).sum(1) / (d - 1.0)
    t = np.arange(d)
    mags = np.stack([np.hypot(v @ np.cos(2 * np.pi * k * t / d),
                              v @ np.sin(2 * np.pi * k * t / d)) * (2.0 / d)
                     for k in range(1, 9)], 1)
    dom = mags.max(1)
    med = np.median(mags, 1) + 1e-9
    return np.column_stack([gmean[:, 0], v.std(1), cmean, shift, spike,
                            dif.mean(1), dif.max(1), zc,
                            np.log(mags + 1e-6), np.log(dom / med), np.log(dom + 1e-6)])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    n, K = F.shape
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Z = np.column_stack([Z, np.ones(n)])
    W = np.zeros((K + 1, C))
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    m = np.zeros_like(W)
    s = np.zeros_like(W)
    for t in range(1, ITERS + 1):
        S = Z @ W
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        g = Z.T @ G
        g[:-1] += L2 * W[:-1]
        m = 0.9 * m + 0.1 * g
        s = 0.999 * s + 0.001 * g * g
        W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(s / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, K, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anfeat: ./infer weights.bin in.rec N — computes the same 20 anomaly features as train.py
 * (in double), standardises, linear scores, argmax. Weights: int32 magic,K,C; f32 mu[K],sd[K],W[K+1][C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *xb, double *F) {
    double v[D], gmean = 0;
    for (int i = 0; i < D; i++) { v[i] = ((double)xb[i] - 127.5) * (8.0 / 255.0); gmean += v[i]; }
    gmean /= D;
    double var = 0;
    for (int i = 0; i < D; i++) var += (v[i] - gmean) * (v[i] - gmean);
    double sd = sqrt(var / D);
    double cmean[4] = {0, 0, 0, 0};
    for (int c = 0; c < 4; c++) {
        for (int i = 0; i < D / 4; i++) cmean[c] += v[c * D / 4 + i];
        cmean[c] /= D / 4;
    }
    double shift = 0;
    for (int c = 0; c < 4; c++) if (fabs(cmean[c] - gmean) > shift) shift = fabs(cmean[c] - gmean);
    double spike = 0;
    for (int i = 0; i < D; i++) {
        double p = v[i ? i - 1 : 0], q = v[i < D - 1 ? i + 1 : D - 1];
        double e = fabs(v[i] - (p + q) / 2.0);
        if (e > spike) spike = e;
    }
    double dmean = 0, dmax = 0;
    for (int i = 0; i < D - 1; i++) {
        double e = fabs(v[i + 1] - v[i]);
        dmean += e; if (e > dmax) dmax = e;
    }
    dmean /= D - 1;
    int zc = 0;
    for (int i = 0; i < D - 1; i++)
        if (((v[i] - gmean) < 0) != ((v[i + 1] - gmean) < 0)) zc++;
    double mags[8];
    for (int k = 1; k <= 8; k++) {
        double re = 0, im = 0;
        for (int i = 0; i < D; i++) {
            double a = 2.0 * M_PI * k * i / D;
            re += v[i] * cos(a); im += v[i] * sin(a);
        }
        re *= 2.0 / D; im *= 2.0 / D;
        mags[k - 1] = sqrt(re * re + im * im);
    }
    double sorted[8];
    memcpy(sorted, mags, sizeof sorted);
    qsort(sorted, 8, sizeof(double), cmpd);
    double med = (sorted[3] + sorted[4]) / 2.0 + 1e-9;
    double dom = mags[0];
    for (int k = 1; k < 8; k++) if (mags[k] > dom) dom = mags[k];
    int f = 0;
    F[f++] = gmean; F[f++] = sd;
    for (int c = 0; c < 4; c++) F[f++] = cmean[c];
    F[f++] = shift; F[f++] = spike; F[f++] = dmean; F[f++] = dmax;
    F[f++] = (double)zc / (D - 1);
    for (int k = 0; k < 8; k++) F[f++] = log(mags[k] + 1e-6);
    F[f++] = log(dom / med);
    F[f++] = log(dom + 1e-6);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x45 || wb[2] != 0x46 || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t K, C;
    memcpy(&K, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (K != 20 || C < 1 || C > 256 || nw != 12L + 4L * (2 * K + (long)(K + 1) * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + K;
    const float *W = sd + K;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[20], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, F);
        for (int c = 0; c < C; c++) {
            double s = W[(long)K * C + c]; /* bias row is last */
            for (int j = 0; j < K; j++)
                s += ((F[j] - (double)mu[j]) / (double)sd[j]) * W[(long)j * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```