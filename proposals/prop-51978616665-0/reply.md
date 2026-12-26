```hypothesis
Family: label-anoseg — unsupervised per-window "segment-fit" features plus a calibrated linear scorer. Each 64-sample window is decoded to floats, then described by 14 cheap statistics that directly match the three injection types: spike (max|v−MA3|, max|second difference|), level shift (|mean(last16)−mean(first16)|, chunk-mean deviations), and frequency change (second-vs-first difference energy ratio, |zero-crossings(first16)−zero-crossings(last16)|), plus mean/std/range/roughness. A logistic regression (with squares of the six most discriminative features) is trained on z-scored features. Since injections are large (±8 sd, +6 sd), a handful of targeted features should separate classes almost linearly, and inference is one pass over 64 bytes plus a 20-dot-product — far cheaper than label-linear's 64×2 table lookups. It should beat label-linear on dev (target ≥0.97 at well under 2000 ins/item). If dev accuracy stays near the 0.905 majority floor, the features fail to capture the injections and the family is dead.
```

```python
"""label-anoseg: segment-fit features + logistic scorer for the anomaly-window task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (float64, computed on decoded samples v = x/255*8-4):
 0 mean, 1 std, 2 mean|v-MA3|, 3 max|v-MA3|, 4 max|2nd diff|, 5 |mean(last16)-mean(first16)|,
 6 sum d2^2/(sum d1^2+eps), 7 mean|d1|, 8..11 chunk(16) mean - global mean, 12 range, 13 |zcross(first16)-zcross(last16)|.
Squares of features 2,3,4,5,6,13 are appended -> G = 20 z-scored inputs. Full-batch Adam logistic regression.
Weights format: int32 magic 0x53454746, int32 F, int32 G, float32 mu[F], sd[F], coef[G], bias[1]."""
import json, struct, sys

import numpy as np

MAGIC = 0x53454746
F = 14
SQ = (2, 3, 4, 5, 6, 13)
NSQ = len(SQ)
G = F + NSQ
ITERS, LR, L2, SEED = 4000, 0.05, 1e-3, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = v.shape[0]
    mean = v.mean(axis=1)
    std = v.std(axis=1)
    pad = np.concatenate([v[:, :1], v, v[:, -1:]], axis=1)
    ma = (pad[:, :-2] + pad[:, 1:-1] + pad[:, 2:]) / 3.0
    res = np.abs(v - ma)
    d1 = np.diff(v, axis=1)
    d2 = np.diff(d1, axis=1)
    m1 = v[:, :16].mean(axis=1)
    m2 = v[:, 48:].mean(axis=1)
    sumd1 = (d1 * d1).sum(axis=1)
    sumd2 = (d2 * d2).sum(axis=1)
    c1 = v[:, :16] - mean[:, None]
    c2 = v[:, 48:] - mean[:, None]
    z1 = np.diff(np.signbit(c1), axis=1).sum(axis=1)
    z2 = np.diff(np.signbit(c2), axis=1).sum(axis=1)
    cols = [mean, std, res.mean(axis=1), res.max(axis=1), np.abs(d2).max(axis=1),
            np.abs(m2 - m1), sumd2 / (sumd1 + 1e-6), np.abs(d1).mean(axis=1)]
    cols += [v[:, i * 16:(i + 1) * 16].mean(axis=1) - mean for i in range(4)]
    cols += [v.max(axis=1) - v.min(axis=1), np.abs(z1 - z2).astype(np.float64)]
    return np.stack(cols, axis=1), n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    A, n = feats(X)
    mu = A.mean(axis=0)
    sd = np.maximum(A.std(axis=0), 1e-9)
    Z = (A - mu) / sd
    Zs = np.concatenate([Z, Z[:, list(SQ)] ** 2], axis=1)
    w = np.zeros(G)
    b = 0.0
    mw = np.zeros(G); vw = np.zeros(G); mb = 0.0; vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Zs @ w + b)))
        e = p - y
        gw = Zs.T @ e / n + L2 * w
        gb = e.mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, F, G)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anoseg inference: ./infer weights.bin in.rec N
 * Recomputes the 14 segment features per window in double, z-scores them, adds the 6 squares,
 * and outputs 1 if the logistic score > 0 else 0. Format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 14
#define NSQ 6
#define G (F + NSQ)
static const int SQ[NSQ] = {2, 3, 4, 5, 6, 13};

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

static void features(const unsigned char *xi, double *f) {
    double v[64], d1[63], d2[62], sum1 = 0, sum2 = 0, max2 = 0, mres = 0, mresmax = 0, md1 = 0;
    double mean = 0, m1 = 0, m2 = 0, cm[4] = {0, 0, 0, 0};
    int i, j;
    for (j = 0; j < 64; j++) { v[j] = (double)xi[j] / 255.0 * 8.0 - 4.0; mean += v[j]; }
    mean /= 64.0;
    for (i = 0; i < 4; i++) cm[i] = 0;
    for (j = 0; j < 64; j++) {
        double p = v[j > 0 ? j - 1 : 0], q = v[j < 63 ? j + 1 : 63];
        double r = fabs(v[j] - (p + v[j] + q) / 3.0);
        mres += r; if (r > mresmax) mresmax = r;
        cm[j / 16] += v[j];
        if (j < 16) m1 += v[j];
        if (j >= 48) m2 += v[j];
    }
    mres /= 64.0; m1 /= 16.0; m2 /= 16.0;
    double var = 0, mn = v[0], mx = v[0];
    for (j = 0; j < 64; j++) {
        double d = v[j] - mean; var += d * d;
        if (v[j] < mn) mn = v[j];
        if (v[j] > mx) mx = v[j];
    }
    var /= 64.0;
    for (j = 0; j < 63; j++) d1[j] = v[j + 1] - v[j];
    for (j = 0; j < 62; j++) d2[j] = d1[j + 1] - d1[j];
    for (j = 0; j < 62; j++) { double a = fabs(d2[j]); sum2 += d2[j] * d2[j]; if (a > max2) max2 = a; }
    for (j = 0; j < 63; j++) { sum1 += d1[j] * d1[j]; md1 += fabs(d1[j]); }
    md1 /= 63.0;
    int z1 = 0, z2 = 0;
    for (j = 0; j < 15; j++) {
        if ((v[j] < mean) != (v[j + 1] < mean)) z1++;
        if ((v[48 + j] < mean) != (v[49 + j] < mean)) z2++;
    }
    f[0] = mean; f[1] = sqrt(var); f[2] = mres; f[3] = mresmax; f[4] = max2;
    f[5] = fabs(m2 - m1); f[6] = sum2 / (sum1 + 1e-6); f[7] = md1;
    for (i = 0; i < 4; i++) f[8 + i] = cm[i] / 16.0 - mean;
    f[12] = mx - mn; f[13] = (double)(z1 > z2 ? z1 - z2 : z2 - z1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x53454746) { fprintf(stderr, "bad weights\n"); return 3; }
    int f_n = hd[1], g_n = hd[2];
    if (f_n != F || g_n != G || nw != 12 + 4L * (2 * f_n + g_n + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + f_n, *w = sd + f_n;
    float bias = w[g_n];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F], z[G];
    unsigned char out[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        for (int j = 0; j < F; j++) z[j] = ((double)f[j] - mu[j]) / sd[j];
        for (int j = 0; j < NSQ; j++) z[F + j] = z[SQ[j]] * z[SQ[j]];
        double s = bias;
        for (int j = 0; j < G; j++) s += w[j] * z[j];
        out[0] = s > 0.0 ? 1 : 0;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```