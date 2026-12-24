```hypothesis
Family: label-resfeat — a weighted logistic regression over hand-engineered residual/derivative features of the decoded
64-sample window (decoded samples, first and second differences, plus scalar summaries: range, sd, mean/max |d1|,
mean(d1^2), lag-1 product of d1, counts of large jumps, mid-window mean shift, and the max over all split points of
|left-mean − right-mean|), standardized on train stats, trained full-batch with Adam (deterministic, no RNG).
Why: the three injected anomalies are all local-structure events — a spike makes huge d1/d2 values, a level shift makes
a large split-point mean difference and mid-window offset, a frequency change raises mean|d1|/mean(d1^2) and lowers
lag-1 correlation. These are position-invariant, so ~200 features should separate far better than label-linear's
per-position byte tables, which must learn each anomaly separately at every offset. Cost is one 200-dot-product pass
per item, comparable to label-linear's 64 table lookups. Failure mode: if dev accuracy does not beat label-linear
(and the majority floor comfortably), the engineered features are not capturing the injected anomaly types and the
family should be dropped.
```

```python
"""label-resfeat: logistic regression over engineered residual/derivative features for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seedless full-batch Adam, single thread)
Weights: int32 magic 0x31524546, int32 NF; float32 mean[NF], isd[NF], w[NF], b."""
import json, struct, sys

import numpy as np

LR, ITERS, L2, POS_W = 0.05, 2000, 1e-3, 4.0
MAGIC, NF = 0x31524546, 200  # 64 + 63 + 62 + 11


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = v[:, 1:] - v[:, :-1]
    d2 = d1[:, 1:] - d1[:, :-1]
    n = v.shape[0]
    a1 = np.abs(d1)
    rng = v.max(1) - v.min(1)
    sd = v.std(1)
    mad1 = a1.mean(1)
    max1 = a1.max(1)
    max2 = np.abs(d2).max(1)
    halfmid = v[:, 32:].mean(1) - v[:, :32].mean(1)
    m2 = (d1 * d1).mean(1)
    x2 = (d1[:, :-1] * d1[:, 1:]).mean(1)
    cnt15 = (a1 > 1.5).sum(1).astype(np.float64)
    cnt3 = (a1 > 3.0).sum(1).astype(np.float64)
    P = np.cumsum(v, axis=1)
    T = P[:, -1:]
    s = np.arange(1, 64)
    left = P[:, :-1] / s
    right = (T - P[:, :-1]) / (64 - s)
    maxsplit = np.abs(left - right).max(1)
    extras = [rng, sd, mad1, max1, max2, halfmid, m2, x2, cnt15, cnt3, maxsplit]
    return np.column_stack([v, d1, d2] + [e[:, None] for e in extras])


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    assert F.shape[1] == NF
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    sw = np.where(y > 0.5, POS_W, 1.0)
    w = np.zeros(NF)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF); mb = 0.0; vb = 0.0
    for t in range(1, ITERS + 1):
        z = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        e = sw * (p - y)
        gw = (Z.T @ e) / n + L2 * w
        gb = e.sum() / n
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, NF)
    out += mu.astype("<f4").tobytes()
    out += (1.0 / sd).astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat: ./infer weights.bin in.rec N — engineered-feature logistic scorer, one byte output per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 200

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

static double v[64], d1[63], d2[62], f[NF];

static void featurize(const unsigned char *xi) {
    int idx = 0;
    for (int j = 0; j < 64; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; f[idx++] = v[j]; }
    for (int j = 0; j < 63; j++) { d1[j] = v[j + 1] - v[j]; f[idx++] = d1[j]; }
    for (int j = 0; j < 62; j++) { d2[j] = d1[j + 1] - d1[j]; f[idx++] = d2[j]; }
    double mx = v[0], mn = v[0], sum = 0, sq = 0;
    for (int j = 0; j < 64; j++) {
        if (v[j] > mx) mx = v[j];
        if (v[j] < mn) mn = v[j];
        sum += v[j]; sq += v[j] * v[j];
    }
    double mean = sum / 64.0;
    double var = sq / 64.0 - mean * mean;
    if (var < 0) var = 0;
    f[idx++] = mx - mn;                                   /* range */
    f[idx++] = sqrt(var);                                 /* sd */
    double a1[63], mad1 = 0, max1 = 0, m2 = 0, x2 = 0;
    int cnt15 = 0, cnt3 = 0;
    for (int j = 0; j < 63; j++) {
        a1[j] = fabs(d1[j]);
        mad1 += a1[j]; m2 += d1[j] * d1[j];
        if (a1[j] > max1) max1 = a1[j];
        if (a1[j] > 1.5) cnt15++;
        if (a1[j] > 3.0) cnt3++;
    }
    f[idx++] = mad1 / 63.0; f[idx++] = max1;
    double max2 = 0;
    for (int j = 0; j < 62; j++) { double a = fabs(d2[j]); if (a > max2) max2 = a; }
    f[idx++] = max2;
    double h1 = 0, h2 = 0;
    for (int j = 0; j < 32; j++) { h1 += v[j]; h2 += v[j + 32]; }
    f[idx++] = h2 / 32.0 - h1 / 32.0;                     /* mid-window mean shift */
    f[idx++] = m2 / 63.0;
    for (int j = 0; j < 62; j++) x2 += d1[j] * d1[j + 1];
    f[idx++] = x2 / 62.0;
    f[idx++] = (double)cnt15; f[idx++] = (double)cnt3;
    double best = 0;
    for (int s = 1; s < 64; s++) {
        double left = 0, right = 0;
        for (int j = 0; j < s; j++) left += v[j];
        for (int j = s; j < 64; j++) right += v[j];
        double diff = fabs(left / s - right / (64 - s));
        if (diff > best) best = diff;
    }
    f[idx++] = best;
    (void)mean;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x31524546 || nf != NF) { fprintf(stderr, "bad weights header\n"); return 3; }
    if (nw != 8L + 4L * (3L * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *isd = mu + NF;
    const float *w = isd + NF;
    float bias; memcpy(&bias, w + NF, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        featurize(xi);
        double s = bias;
        for (int j = 0; j < NF; j++) s += w[j] * ((f[j] - (double)mu[j]) * (double)isd[j]);
        out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```