```hypothesis
label-resid: normal-template residual detector. Train: build the mean template from label-0
windows, turn each window into four residual features (mean squared residual, peak |residual|,
mean residual, mean |residual|), standardize, and fit logistic regression by fixed-iteration
gradient descent; the decision threshold is chosen on the card's tuning split (last 20% of
train.in), then the model is retrained on all of train.in. Spikes, level shifts and frequency
changes all raise residual energy position-invariantly, so this should exceed label-linear on
dev accuracy. It has failed if dev accuracy is not above majority (~89.5%) or above label-linear.
```

```python
"""label-resid: template-residual anomaly detector for fixed 64-sample byte windows.

Learns a "normal" template from label-0 training windows, converts each window to residual
features (mean squared residual, peak |residual|, mean residual, mean |residual|),
standardizes them, and fits a logistic regression by deterministic gradient descent. The
operating threshold is chosen on the card's tuning split (last 20% of train.in, file order);
final parameters are trained on all of train.in. Exported little-endian doubles: magic
0x52455349, d, nfeat, classes, mu[d], fmean[4], fstd[4], w[4], b, thr."""
import json
import math
import struct
import sys

import numpy as np

SEED = 20270822
LR0 = 0.5
L2 = 1e-3
EPOCHS = 5000


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i + 4 <= len(data):
        k = struct.unpack_from("<I", data, i)[0]
        if i + 4 + k > len(data):
            break
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    p = np.empty_like(z)
    pos = z >= 0
    p[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    p[~pos] = ez / (1.0 + ez)
    return p


def main():
    card = json.load(open(sys.argv[1]))
    d = int(card["input"]["bytes"])
    xrec = records(sys.argv[2])
    yrec = records(sys.argv[3])
    X = np.frombuffer(b"".join(xrec), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.frombuffer(b"".join(yrec), dtype=np.uint8).astype(np.int64)
    n = X.shape[0]
    xs = X * (8.0 / 255.0) - 4.0

    normal = xs[y == 0]
    mu = normal.mean(axis=0) if normal.shape[0] else np.zeros(d, np.float64)

    r = xs - mu
    e2 = (r * r).mean(axis=1)
    einf = np.abs(r).max(axis=1)
    dc = r.mean(axis=1)
    e1 = np.abs(r).mean(axis=1)
    F = np.column_stack([e2, einf, dc, e1]).astype(np.float64)

    fmean = F.mean(axis=0)
    fstd = F.std(axis=0)
    fstd[fstd == 0.0] = 1.0
    Z = (F - fmean) / fstd

    rng = np.random.default_rng(SEED)
    w = rng.normal(0.0, 0.1, size=4)
    b = 0.0
    lr = LR0
    for _ in range(EPOCHS):
        p = sigmoid(Z @ w + b)
        diff = p - y
        grad = (Z.T @ diff) / n + L2 * w
        gb = diff.mean()
        w -= lr * grad
        b -= lr * gb
        lr *= 0.999

    cut = int(math.floor(0.8 * n))
    if n > 1 and cut >= n:
        cut = n - 1
    scores = Z[cut:] @ w + b
    pt = sigmoid(scores)
    ytu = y[cut:]
    best_thr = 0.5
    best_acc = -1.0
    for thr in np.linspace(0.0, 1.0, 1001):
        acc = float(((pt >= thr).astype(np.int64) == ytu).mean())
        if acc > best_acc:
            best_acc = acc
            best_thr = float(thr)

    out = struct.pack("<4i", 0x52455349, d, 4, 2)
    out += mu.astype("<f8").tobytes()
    out += fmean.astype("<f8").tobytes()
    out += fstd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes()
    out += struct.pack("<dd", b, best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: template-residual anomaly detector. ./infer weights.bin in.rec N
 * Weights (little-endian): int32 magic 0x52455349, d, nfeat, classes; double mu[d];
 * double fmean[4], fstd[4], w[4]; double b, thr. Output record: one byte class index. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (*n && fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | ((uint32_t)buf[*pos + 1] << 8) |
                 ((uint32_t)buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + (long)k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {(unsigned char)(k & 255), (unsigned char)((k >> 8) & 255),
                          (unsigned char)((k >> 16) & 255), (unsigned char)((k >> 24) & 255)};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

static double sigmoid(double z) {
    if (z >= 0.0) return 1.0 / (1.0 + exp(-z));
    double ez = exp(z);
    return ez / (1.0 + ez);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    long N = atol(argv[3]);
    unsigned char *hd = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, nfeat, classes;
    memcpy(&magic, hd, 4);
    memcpy(&d, hd + 4, 4);
    memcpy(&nfeat, hd + 8, 4);
    memcpy(&classes, hd + 12, 4);
    if (magic != 0x52455349 || d < 1 || nfeat != 4 || classes != 2) {
        fprintf(stderr, "bad weights\n");
        return 3;
    }
    long need = 16 + 8L * ((long)d + 4L + 4L + 4L + 1L + 1L);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *base = (const double *)(hd + 16);
    const double *mu = base;
    const double *fmean = mu + d;
    const double *fstd = fmean + 4;
    const double *w = fstd + 4;
    double b = w[4];
    double thr = w[5];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *r = malloc(sizeof(double) * (size_t)d);
    if (!r) { fprintf(stderr, "alloc failed\n"); return 3; }
    long pos = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double e2 = 0.0, einf = 0.0, dc = 0.0, e1 = 0.0;
        for (int j = 0; j < d; j++) {
            double v = (double)xi[j] * (8.0 / 255.0) - 4.0;
            double rr = v - mu[j];
            double a = rr < 0.0 ? -rr : rr;
            e2 += rr * rr;
            dc += rr;
            e1 += a;
            if (a > einf) einf = a;
        }
        e2 /= (double)d;
        dc /= (double)d;
        e1 /= (double)d;
        double score = b;
        score += w[0] * ((e2 - fmean[0]) / fstd[0]);
        score += w[1] * ((einf - fmean[1]) / fstd[1]);
        score += w[2] * ((dc - fmean[2]) / fstd[2]);
        score += w[3] * ((e1 - fmean[3]) / fstd[3]);
        unsigned char out = sigmoid(score) >= thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    free(r);
    if (x) free(x);
    free(hd);
    return 0;
}
```