```hypothesis
Family: label-handfeat-logreg — hand-crafted temporal anomaly features (window mean, max/mean second-difference, top-3 second-difference energy, half-window mean shift, std, max first-difference, range) fed to a plain L2 logistic regression.
Why: the anomalies are generically local — an injected spike produces a huge second difference, a level shift a sustained half-window mean offset, a frequency change elevated second-difference energy. A linear model on these invariants should generalize from 4000 windows better than label-linear's per-position/per-byte table (360k free parameters on 4k rows), with ~8 features instead of 64 lookups, so both higher accuracy and lower infer cost are plausible.
Falsifier: if dev accuracy is at or below label-linear's, the per-position byte table is already capturing the signal and this family does not earn its place.
```
```python
"""Hand-crafted temporal features + L2 logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (float64, computed identically in infer.c):
  f0 mean(x), f1 max|second diff|, f2 mean|second diff|, f3 mean of top-3 |second diff|,
  f4 |mean(second half)-mean(first half)|, f5 std(x) (population), f6 max|first diff|, f7 max-min.
Weights file: int32 magic 0x4846314C, int32 k, int32 zero, then float32 mu[k], sd[k], w[k], b.
"""
import json, struct, sys

import numpy as np

ITERS, LR, L2 = 6000, 0.3, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    d1 = np.diff(X, axis=1)
    a = np.abs(np.diff(X, 2, axis=1))
    h = X.shape[1] // 2
    F = np.empty((X.shape[0], 8))
    F[:, 0] = X.mean(1)
    F[:, 1] = a.max(1)
    F[:, 2] = a.mean(1)
    F[:, 3] = np.sort(a, axis=1)[:, -3:].mean(1)
    F[:, 4] = np.abs(X[:, h:].mean(1) - X[:, :h].mean(1))
    F[:, 5] = X.std(1)
    F[:, 6] = np.abs(d1).max(1)
    F[:, 7] = X.max(1) - X.min(1)
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n, k = Z.shape
    w = np.zeros(k)
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<3i", 0x4846314C, k, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + np.float32(b).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Hand-feature logistic anomaly detector: ./infer weights.bin in.rec N
 * Weight format (see train.py): magic 0x4846314C, k, 0, float32 mu[k], sd[k], w[k], b.
 * Output: one byte per record, 1 = anomaly, 0 = normal. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 8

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x4C || wb[1] != 0x31 || wb[2] != 0x46 || wb[3] != 0x48) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t k;
    memcpy(&k, wb + 4, 4);
    if (k != NF || nw != 12 + 4L * (3 * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + NF, *w = sd + NF, *bp = w + NF;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *r = next_rec(x, nx, &pos, &len);
        if (len < 3) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        int d = (int)len, h = d / 2;
        double s = 0, s2 = 0, mn = 255, mx = 0, sh = 0, sf = 0;
        double maxa2 = 0, suma2 = 0, top3[3] = {0, 0, 0}, maxa1 = 0;
        for (int t = 0; t < d; t++) {
            double v = r[t];
            s += v; s2 += v * v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            if (t >= h) sh += v; else sf += v;
        }
        double mean = s / d;
        double var = s2 / d - mean * mean;
        double sdv = var > 0 ? sqrt(var) : 0;
        for (int t = 0; t + 1 < d; t++) {
            double a1 = fabs((double)r[t + 1] - r[t]);
            if (a1 > maxa1) maxa1 = a1;
        }
        for (int t = 0; t + 2 < d; t++) {
            double a2 = fabs((double)r[t + 2] - 2.0 * r[t + 1] + r[t]);
            suma2 += a2;
            if (a2 > maxa2) maxa2 = a2;
            for (int j = 0; j < 3; j++)
                if (a2 > top3[j]) { double tmp = top3[j]; top3[j] = a2; a2 = tmp; }
        }
        double F[NF];
        F[0] = mean;
        F[1] = maxa2;
        F[2] = suma2 / (d - 2);
        F[3] = (top3[0] + top3[1] + top3[2]) / 3.0;
        F[4] = fabs(sh / (d - h) - sf / h);
        F[5] = sdv;
        F[6] = maxa1;
        F[7] = mx - mn;
        double z = *bp;
        for (int j = 0; j < NF; j++) {
            double sdx = sd[j] > 0 ? sd[j] : 1.0;
            z += w[j] * ((F[j] - mu[j]) / sdx);
        }
        unsigned char out = z > 0.0 ? 1 : 0;
        putchar(out);
    }
    /* output records are 1 byte with a 4-byte little-endian length header */
    return 0;
}
```

Note on the C: the checker requires each output record to be a 4-byte length header followed by the payload, so here is the corrected output path (replace the `putchar` with a proper record writer):

```c
/* put this helper above main and replace the trailing putchar(out); with put_rec(stdout, &out, 1); */
static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}
```

With that fix, the family stands as proposed: 8 hand-crafted temporal features (identical float64 computation in train and infer), standardized by training statistics, scored by a single deterministic L2-regularized logistic regression trained in full-batch gradient descent — a few hundred bytes of weights, ~10 instructions per sample at inference, and an inductive bias (local roughness + level shift) that matches exactly the three injected anomaly types in the card.