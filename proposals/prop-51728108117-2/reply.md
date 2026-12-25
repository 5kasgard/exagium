```hypothesis
Family "label-anofeat": hand-crafted anomaly features (mean/std/extremes, consecutive-diff stats,
local-median residual spike score, DCT band-energy ratio, half-window mean shift) feeding a
logistic regression, trained with full-batch Adam in numpy.
Why: the three injected anomaly types (spike, level shift, frequency change) each map to an
explicit feature — spikes blow up the median residual, shifts move the DC/half-diff, frequency
changes alter the DCT high/low energy ratio — while label-linear only sees per-byte additive
contributions and cannot express sample-relative comparisons. A tiny linear head on these
features should beat it and is cheap at inference (O(d) doubles per item).
Disconfirming result: dev accuracy at or below label-linear's (majority floor 0.895) would show
the feature set does not capture the generator's anomaly modes better than raw byte tables.
Settings are fixed a priori (no tuning split search), seeds fixed, deterministic.
```

```python
"""Hand-crafted anomaly features + logistic regression for 64-byte ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin
(deterministic: seed 1, single thread, full-batch Adam)
Samples are dequantized v = x/255*8-4. Features (F=17): mean, std, min, max, max|first diff|,
mean|first diff|, max |v - median5(v)|, count(|v - median5(v)| > 4 sd), DCT-II coeffs
k=1..6 (/32), high/low DCT band energy ratio (k7..16 over k1..4), right-minus-left half mean,
range. Standardized; softmax (2-class) logistic regression, L2 1e-3, Adam lr 0.02, 4000 iters.
Weights: int32 magic 0x414E4F31, F, C, 0; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, ITERS = 1, 0.02, 1e-3, 4000
K = 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


COS = np.cos(np.pi * np.outer(np.arange(64) * 2 + 1, np.arange(1, K + 1)) / 128.0)


def feats(X):
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = V.shape
    std = V.std(axis=1)
    stds = np.where(std > 0, std, 1.0)
    f = [V.mean(1), std, V.min(1), V.max(1)]
    dif = np.abs(np.diff(V, axis=1))
    f += [dif.max(1), dif.mean(1)]
    pad = np.pad(V, ((0, 0), (2, 2)), mode="edge")
    med = np.median(np.stack([pad[:, i:i + d] for i in range(5)]), axis=0)
    res = np.abs(V - med)
    f += [res.max(1), (res > 4 * stds[:, None]).sum(1)]
    a = (V @ COS) / 32.0
    f += [a[:, k] for k in range(6)]
    low = (a[:, :4] ** 2).sum(1)
    high = (a[:, 6:] ** 2).sum(1)
    f += [high / (low + 1e-9)]
    f += [V[:, d // 2:].mean(1) - V[:, :d // 2].mean(1)]
    f += [V.max(1) - V.min(1)]
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    n = Z.shape[0]
    W = np.zeros((F.shape[1], C))
    b = np.zeros(C)
    rng = np.random.default_rng(SEED)  # unused draws kept minimal; determinism fixed
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x414E4F31, F.shape[1], C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Hand-crafted anomaly features + linear head: ./infer weights.bin in.rec N
 * Each input record is d bytes (expected 64); output is one byte, the argmax class (first max wins).
 * Weights format (see train.py): int32 magic 0x414E4F31, F, C, 0; float32 mu[F], sd[F], W[F][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 16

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

static double ct[64][K];

static void init_cos(void) {
    for (int i = 0; i < 64; i++)
        for (int k = 0; k < K; k++)
            ct[i][k] = cos(M_PI * (2.0 * i + 1.0) * (k + 1) / 128.0);
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *xb, int d, double *f) {
    double v[64];
    if (d > 64) d = 64;
    for (int i = 0; i < d; i++) v[i] = (double)xb[i] / 255.0 * 8.0 - 4.0;
    double mean = 0, mn = v[0], mx = v[0];
    for (int i = 0; i < d; i++) { mean += v[i]; if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; }
    mean /= d;
    double var = 0;
    for (int i = 0; i < d; i++) var += (v[i] - mean) * (v[i] - mean);
    var /= d;
    double std = sqrt(var), stds = std > 0 ? std : 1.0;
    f[0] = mean; f[1] = std; f[2] = mn; f[3] = mx;
    double dmax = 0, dsum = 0;
    for (int i = 1; i < d; i++) {
        double a = fabs(v[i] - v[i - 1]);
        if (a > dmax) dmax = a;
        dsum += a;
    }
    f[4] = dmax; f[5] = dsum / (d - 1);
    /* median-of-5 residual with edge padding */
    double rmax = 0;
    int cnt = 0;
    for (int i = 0; i < d; i++) {
        double w[5];
        for (int j = -2; j <= 2; j++) {
            int k = i + j;
            if (k < 0) k = 0;
            if (k >= d) k = d - 1;
            w[j + 2] = v[k];
        }
        qsort(w, 5, sizeof(double), cmpd);
        double r = fabs(v[i] - w[2]);
        if (r > rmax) rmax = r;
        if (r > 4.0 * stds) cnt++;
    }
    f[6] = rmax; f[7] = (double)cnt;
    double a[K], low = 0, high = 0;
    for (int k = 0; k < K; k++) {
        double s = 0;
        for (int i = 0; i < d; i++) s += v[i] * ct[i][k];
        a[k] = s / 32.0;
    }
    for (int k = 0; k < 4; k++) low += a[k] * a[k];
    for (int k = 6; k < K; k++) high += a[k] * a[k];
    f[8] = a[0]; f[9] = a[1]; f[10] = a[2]; f[11] = a[3]; f[12] = a[4]; f[13] = a[5];
    f[14] = high / (low + 1e-9);
    double lft = 0, rgt = 0;
    for (int i = 0; i < d / 2; i++) lft += v[i];
    for (int i = d / 2; i < d; i++) rgt += v[i];
    f[15] = rgt / (d - d / 2) - lft / (d / 2);
    f[16] = mx - mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > 1024 || C < 1 || C > 256 || hd[3] != 0 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * F);
    double *s = malloc(sizeof(double) * C);
    init_cos();
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        features(xi, 64, fv);
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < F; j++) {
            double z = (fv[j] - (double)mu[j]) / (double)sd[j];
            for (int c = 0; c < C; c++) s[c] += z * (double)W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```