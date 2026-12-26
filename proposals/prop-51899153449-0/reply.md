```hypothesis
label-anomlin: 12 handcrafted time-domain features (spike, level-shift, and frequency-change detectors) plus standardized logistic regression. Anomalies are localized deviations, so aggregated features are more sample-efficient and phase-robust than a raw-byte linear model, while inference is far cheaper. Fails if dev accuracy does not exceed majority (~89.5%) or match label-linear accuracy at much lower per-item cost.
```

```python
import json, struct, sys

import numpy as np

SEED = 2027
LR = 0.05
L2 = 1e-3
EPOCHS = 3000
BATCH = 256
NF = 12
MAGIC = 0x414E4F4C  # "ANOL"


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    # X: (n, 64) float64 in approx original scale
    n = X.shape[0]
    mu = X.mean(axis=1, keepdims=True)
    xc = X - mu
    sd = np.sqrt((xc * xc).mean(axis=1)) + 1e-9
    f1 = mu[:, 0]
    f2 = sd
    f3 = X.max(axis=1) - X.min(axis=1)
    d1 = np.diff(X, axis=1)
    f4 = np.abs(d1).max(axis=1)
    med = np.median(X, axis=1)
    f5 = np.abs(X - med[:, None]).max(axis=1)
    f6 = np.abs(X[:, :32].mean(axis=1) - X[:, 32:].mean(axis=1))
    f7 = np.abs(X[:, :32].std(axis=1) - X[:, 32:].std(axis=1))
    f8 = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1).astype(np.float64)
    num = (xc[:, :-1] * xc[:, 1:]).sum(axis=1)
    den = (xc * xc).sum(axis=1) + 1e-9
    f9 = num / den
    d2 = np.abs(X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2])
    f10 = d2.mean(axis=1)
    f11 = d2.max(axis=1)
    f12 = np.abs(d1).sum(axis=1) / (np.abs(X).sum(axis=1) + 1e-9)
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    X = Xb.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = X.shape[0]

    F = feats(X)
    fmu = F.mean(axis=0)
    fsd = F.std(axis=0) + 1e-9
    Zs = (F - fmu) / fsd
    Z = np.concatenate([Zs, np.ones((n, 1))], axis=1)
    k = Z.shape[1]

    pos = (y > 0.5).sum()
    neg = n - pos
    pw = (neg / pos) if pos > 0 else 1.0
    sw = np.where(y > 0.5, pw, 1.0)

    rng = np.random.default_rng(SEED)
    W = rng.normal(0.0, 0.1, k)
    m = np.zeros(k)
    v = np.zeros(k)
    b1_, b2_, eps = 0.9, 0.999, 1e-8
    steps = (n + BATCH - 1) // BATCH

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            yy = y[idx]
            w = sw[idx]
            logits = np.clip(z @ W, -60.0, 60.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (z.T @ ((p - yy) * w)) / len(idx) + L2 * W
            t = epoch * steps + s // BATCH + 1
            m = b1_ * m + (1.0 - b1_) * grad
            v = b2_ * v + (1.0 - b2_) * grad * grad
            mc = m / (1.0 - b1_ ** t)
            vc = v / (1.0 - b2_ ** t)
            W -= LR * mc / (np.sqrt(vc) + eps)

    out = (struct.pack("<2i", MAGIC, NF)
           + fmu.astype("<f8").tobytes()
           + fsd.astype("<f8").tobytes()
           + W.astype("<f8").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 12
#define MAGIC 0x414E4F4Cu  /* "ANOL" */

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END);
    *n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (*n && fread(b, 1, *n, f) != (size_t)*n) {
        fprintf(stderr, "short read %s\n", p);
        exit(3);
    }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | ((uint32_t)buf[*pos + 1] << 8)
               | ((uint32_t)buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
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

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = (uint32_t)wb[0] | ((uint32_t)wb[1] << 8) | ((uint32_t)wb[2] << 16) | ((uint32_t)wb[3] << 24);
    uint32_t nfeat = (uint32_t)wb[4] | ((uint32_t)wb[5] << 8) | ((uint32_t)wb[6] << 16) | ((uint32_t)wb[7] << 24);
    if (magic != MAGIC || nfeat != NF) { fprintf(stderr, "bad weights magic/feat\n"); return 3; }
    long need = 8 + 16L * (long)nfeat + 8L * ((long)nfeat + 1);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }

    double fmu[NF], fsd[NF], W[NF + 1];
    memcpy(fmu, wb + 8, sizeof(fmu));
    memcpy(fsd, wb + 8 + sizeof(fmu), sizeof(fsd));
    memcpy(W, wb + 8 + sizeof(fmu) + sizeof(fsd), sizeof(W));

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xx[64], xc[64], sorted[64], z[NF + 1];

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) xx[j] = (double)xi[j] / 255.0 * 8.0 - 4.0;

        double sum = 0.0;
        for (int j = 0; j < 64; j++) sum += xx[j];
        double mean = sum / 64.0;
        double ss = 0.0;
        for (int j = 0; j < 64; j++) { double t = xx[j] - mean; xc[j] = t; ss += t * t; }
        double sd = sqrt(ss / 64.0) + 1e-9;

        double f1 = mean;
        double f2 = sd;
        double mx = xx[0], mn = xx[0];
        for (int j = 1; j < 64; j++) { if (xx[j] > mx) mx = xx[j]; if (xx[j] < mn) mn = xx[j]; }
        double f3 = mx - mn;

        double f4 = 0.0;
        for (int j = 0; j < 63; j++) { double d = fabs(xx[j + 1] - xx[j]); if (d > f4) f4 = d; }

        for (int j = 0; j < 64; j++) sorted[j] = xx[j];
        qsort(sorted, 64, sizeof(double), cmp_d);
        double med = (sorted[31] + sorted[32]) / 2.0;
        double f5 = 0.0;
        for (int j = 0; j < 64; j++) { double d = fabs(xx[j] - med); if (d > f5) f5 = d; }

        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < 32; j++) m1 += xx[j];
        for (int j = 32; j < 64; j++) m2 += xx[j];
        m1 /= 32.0;
        m2 /= 32.0;
        double f6 = fabs(m1 - m2);

        double s1 = 0.0, s2 = 0.0;
        for (int j = 0; j < 32; j++) { double t = xx[j] - m1; s1 += t * t; }
        for (int j = 32; j < 64; j++) { double t = xx[j] - m2; s2 += t * t; }
        double f7 = fabs(sqrt(s1 / 32.0) - sqrt(s2 / 32.0));

        long zc = 0;
        for (int j = 0; j < 63; j++) if (xc[j] * xc[j + 1] < 0.0) zc++;
        double f8 = (double)zc;

        double num = 0.0, den = 0.0;
        for (int j = 0; j < 64; j++) den += xc[j] * xc[j];
        for (int j = 0; j < 63; j++) num += xc[j] * xc[j + 1];
        double f9 = num / (den + 1e-9);

        double f10 = 0.0, f11 = 0.0;
        for (int j = 0; j < 62; j++) {
            double d = fabs(xx[j + 2] - 2.0 * xx[j + 1] + xx[j]);
            f10 += d;
            if (d > f11) f11 = d;
        }
        f10 /= 62.0;

        double tv = 0.0, ax = 0.0;
        for (int j = 0; j < 63; j++) tv += fabs(xx[j + 1] - xx[j]);
        for (int j = 0; j < 64; j++) ax += fabs(xx[j]);
        double f12 = tv / (ax + 1e-9);

        double vals[NF] = {f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12};
        double logit = W[NF];
        for (int f = 0; f < NF; f++) {
            z[f] = (vals[f] - fmu[f]) / fsd[f];
            logit += W[f] * z[f];
        }
        double p = 1.0 / (1.0 + exp(-logit));
        unsigned char out = (p >= 0.5) ? 1u : 0u;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```