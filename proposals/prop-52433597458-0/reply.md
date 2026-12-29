```hypothesis
Family: label-anomaly-ftr — a handcrafted-feature linear model. Decode each byte window back to
signal values, extract 15 interpretable anomaly features (spike residual vs a 5-point running median,
level-shift score from prefix-mean splits, max first/second differences, block-mean spread for
frequency changes, zero crossings, autocorrelations, summary stats), then train a class-weighted
logistic regressor on the z-scored features (pure numpy, fixed iteration count, no RNG, so
reproduce is byte-identical). Anomalies here are local-structure events (spike / shift / frequency
change) that a per-byte linear table must approximate piecewise; these features expose each anomaly
type nearly linearly separably, so accuracy should beat label-linear while inference is ~15 cheap
scans of 64 bytes (lower ns/item). Failure mode: if dev accuracy <= label-linear's, the features are
not capturing the injected anomalies and the family should be dropped.
```

```python
"""label-anomaly-ftr: handcrafted anomaly features + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Weights: int32 magic 0x414E4631, K features, 2 classes, 0; float32 mu[K], sd[K], W[K], b."""
import json, struct, sys

import numpy as np

K_FEATS = 15
ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(v):
    m = v.mean()
    d1 = np.diff(v)
    d2 = np.diff(v, 2)
    # spike: max |v - 5-point median| for t in 2..61
    resid = 0.0
    for t in range(2, 62):
        w = np.sort(v[t - 2:t + 3])
        r = abs(v[t] - w[2])
        if r > resid:
            resid = r
    # level shift: max |prefix mean - suffix mean|, split t in 8..56
    cs = np.cumsum(v)
    tot = cs[-1]
    ts = np.arange(8, 57)
    shift = np.abs(cs[ts - 1] / ts - (tot - cs[ts - 1]) / (64 - ts)).max()
    s2 = ((v - m) ** 2).sum() or 1.0
    ac = lambda k: ((v[:-k] - m) * (v[k:] - m)).sum() / s2
    zc = int(((v[:-1] - m) * (v[1:] - m) < 0).sum())
    bm = v.reshape(8, 8).mean(axis=1)
    return np.array([m, v.std(), v.min(), v.max(), v.max() - v.min(),
                     np.abs(d1).mean(), np.abs(d1).max(), np.abs(d2).max(),
                     resid, shift, float(zc), ac(1), ac(8),
                     bm.max() - bm.min(), bm.std()])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    V = (X.astype(np.float64) * (8.0 / 255.0)) - 4.0
    F = np.stack([feats(v) for v in V])  # n x K
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    n1 = max(int((y == 1).sum()), 1)
    n0 = max(int((y == 0).sum()), 1)
    wts = np.where(y == 1, n / (2.0 * n1), n / (2.0 * n0))
    W = np.zeros(K_FEATS)
    b = 0.0
    mw = np.zeros(K_FEATS); vw = np.zeros(K_FEATS)
    mb = vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ W + b)))
        g = (p - y) * wts
        gw = (Z.T @ g) / n + L2 * W
        gb = g.sum() / n
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x414E4631, K_FEATS, 2, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomaly-ftr: ./infer weights.bin in.rec N — handcrafted features + logistic.
 * Weights: int32 magic 0x414E4631, K, C=2, 0; float32 mu[K], sd[K], W[K], b. */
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
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

#define D 64
#define K 15

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void feats(const unsigned char *xb, double *f) {
    double v[D], m = 0;
    for (int i = 0; i < D; i++) { v[i] = xb[i] * (8.0 / 255.0) - 4.0; m += v[i]; }
    m /= D;
    double s2 = 0, mn = v[0], mx = v[0], mad1 = 0, md1 = 0, md2 = 0;
    for (int i = 0; i < D; i++) {
        s2 += (v[i] - m) * (v[i] - m);
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
    }
    for (int i = 0; i + 1 < D; i++) {
        double d = v[i + 1] - v[i], a = fabs(d);
        mad1 += a; if (a > md1) md1 = a;
    }
    mad1 /= D - 1;
    for (int i = 0; i + 2 < D; i++) {
        double a = fabs(v[i + 2] - 2 * v[i + 1] + v[i]);
        if (a > md2) md2 = a;
    }
    /* spike: max |v[t] - median of v[t-2..t+2]| */
    double resid = 0, w[5];
    for (int t = 2; t < D - 2; t++) {
        for (int j = 0; j < 5; j++) w[j] = v[t - 2 + j];
        qsort(w, 5, sizeof(double), cmpd);
        double r = fabs(v[t] - w[2]);
        if (r > resid) resid = r;
    }
    /* level shift */
    double cs[D], tot = 0, shift = 0;
    for (int i = 0; i < D; i++) { tot += v[i]; cs[i] = tot; }
    for (int t = 8; t <= 56; t++) {
        double s = fabs(cs[t - 1] / t - (tot - cs[t - 1]) / (D - t));
        if (s > shift) shift = s;
    }
    /* zero crossings, autocorr lag 1 and 8 */
    int zc = 0;
    double ac1 = 0, ac8 = 0;
    for (int i = 0; i + 1 < D; i++) if ((v[i] - m) * (v[i + 1] - m) < 0) zc++;
    for (int i = 0; i + 1 < D; i++) ac1 += (v[i] - m) * (v[i + 1] - m);
    for (int i = 0; i + 8 < D; i++) ac8 += (v[i] - m) * (v[i + 8] - m);
    if (s2 <= 0) s2 = 1;
    ac1 /= s2; ac8 /= s2;
    /* block means (8 blocks of 8) */
    double bmn[8], bmax = -1e30, bmin = 1e30, bm2 = 0, bmean = 0;
    for (int b = 0; b < 8; b++) {
        double s = 0;
        for (int i = 0; i < 8; i++) s += v[b * 8 + i];
        bmn[b] = s / 8;
        if (bmn[b] > bmax) bmax = bmn[b];
        if (bmn[b] < bmin) bmin = bmn[b];
        bmean += bmn[b];
    }
    bmean /= 8;
    for (int b = 0; b < 8; b++) bm2 += (bmn[b] - bmean) * (bmn[b] - bmean);
    double sd = sqrt(bm2 / 8);
    f[0] = m; f[1] = sqrt(s2 / D); f[2] = mn; f[3] = mx; f[4] = mx - mn;
    f[5] = mad1; f[6] = md1; f[7] = md2; f[8] = resid; f[9] = shift;
    f[10] = (double)zc; f[11] = ac1; f[12] = ac8; f[13] = bmax - bmin; f[14] = sd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4631 || hd[1] != K || hd[2] != 2 ||
        nw != 16 + 4L * (3 * K + 1)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + K, *W = sd + K;
    float bf; memcpy(&bf, W + K, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[K], z[K];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feats(xi, f);
        double s = b;
        for (int j = 0; j < K; j++) { z[j] = (f[j] - mu[j]) / sd[j]; s += z[j] * W[j]; }
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```