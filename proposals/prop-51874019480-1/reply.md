```hypothesis
Family: label-featlog — hand-crafted temporal features (z-scored samples, first differences, per-block means/ranges over 8 blocks of 8, plus window scalars: max |first difference|, max deviation from the window mean, max adjacent-block mean contrast) fed to a weighted logistic regression (Adam, seeded, deterministic).
Why: the three anomaly types are local/temporal — an injected spike is a huge first difference, a level shift is a block-mean contrast, a frequency change alters local block structure. A linear model on raw bytes must spend capacity re-learning these per position; explicit difference/contrast features expose them directly with ~146 dims, so they should generalize better than the per-position byte tables of label-linear, at similar or lower inference cost (one 146-dot product per item).
Failure mode: if dev accuracy of the feature model is <= label-linear's, the sinusoid baseline already captures everything and the extra features are redundant.
```

```python
"""label-featlog: temporal-feature logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (per item, in order): 64 raw bytes mapped to sample units (b/255*8-4), 63 first differences,
8 block means (8 blocks of 8), 8 block ranges, 3 scalars (max |diff|, max |x - mean|, max adjacent
block-mean contrast). All features standardized with training mu/sd. Weighted logistic regression
(positive weight 3.0), Adam lr 3e-2, L2 1e-4, batch 128, 200 epochs, full reproducibility.
Weights format: int32 magic 0x50415433, int32 nf; float32 mu[nf], sd[nf], w[nf], b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS, POSW = 1, 3e-2, 1e-4, 128, 200, 3.0
MAGIC = 0x50415433


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    xb = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = xb.shape[0]
    dif = np.diff(xb, axis=1)
    blk = xb.reshape(n, 8, 8)
    bm = blk.mean(2)
    br = blk.max(2) - blk.min(2)
    maxdif = np.abs(dif).max(1)[:, None]
    maxdev = np.abs(xb - xb.mean(1, keepdims=True)).max(1)[:, None]
    maxbc = np.abs(np.diff(bm, axis=1)).max(1)[:, None]
    return np.concatenate([xb, dif, bm, br, maxdif, maxdev, maxbc], axis=1)


def main():
    json.load(open(sys.argv[1]))  # card read for contract compliance
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    nf = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-8] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    n = Z.shape[0]
    cw = np.where(y > 0.5, POSW, 1.0)
    rng = np.random.default_rng(SEED)
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf)
    mb = 0.0; vb = 0.0
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zz, yy, cc = Z[idx], y[idx], cw[idx]
            z = zz @ w + b
            p = 1.0 / (1.0 + np.exp(-z))
            g = (p - yy) * cc
            gsum = g.sum() / cc.sum()
            gw = zz.T @ g / cc.sum() + L2 * w
            gb = gsum
            t += 1
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = (struct.pack("<Ii", MAGIC, nf)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + w.astype("<f4").tobytes() + struct.pack("<f", b))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog inference: ./infer weights.bin in.rec N
 * Recomputes the same temporal features as train.py, standardizes with stored mu/sd,
 * scores with logistic weights, outputs 1 byte (class 1 if score > 0 else 0).
 * Format: int32 magic 0x50415433, int32 nf, float32 mu[nf], sd[nf], w[nf], b. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF_TOTAL 146
#define MAGIC 0x50415433

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, unsigned char c) {
    unsigned char h[4] = {1, 0, 0, 0};
    fwrite(h, 1, 4, f); fwrite(&c, 1, 1, f);
}

static double feat[NF_TOTAL];

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != NF_TOTAL || nw != 8L + 4L * (3L * nf + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + nf;
    const float *w = sd + nf;
    float bf; memcpy(&bf, w + nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        const unsigned char *r = x + pos + 4;
        pos += 4 + k;
        double xb[64], bm[8], br[8];
        double mean = 0.0;
        for (int j = 0; j < 64; j++) { xb[j] = (double)r[j] / 255.0 * 8.0 - 4.0; mean += xb[j]; }
        mean /= 64.0;
        double maxdif = 0.0, maxdev = 0.0;
        for (int j = 0; j < 63; j++) {
            double d = xb[j + 1] - xb[j];
            feat[j + 64] = d;
            double a = d < 0 ? -d : d;
            if (a > maxdif) maxdif = a;
        }
        for (int bI = 0; bI < 8; bI++) {
            double s = 0.0, mx = xb[bI * 8], mn = xb[bI * 8];
            for (int j = 0; j < 8; j++) {
                double v = xb[bI * 8 + j];
                s += v;
                if (v > mx) mx = v;
                if (v < mn) mn = v;
            }
            bm[bI] = s / 8.0;
            br[bI] = mx - mn;
        }
        double maxbc = 0.0;
        for (int bI = 0; bI < 7; bI++) {
            double d = bm[bI + 1] - bm[bI];
            if (d < 0) d = -d;
            if (d > maxbc) maxbc = d;
        }
        for (int j = 0; j < 64; j++) {
            feat[j] = xb[j];
            double a = xb[j] - mean;
            if (a < 0) a = -a;
            if (a > maxdev) maxdev = a;
        }
        for (int bI = 0; bI < 8; bI++) { feat[127 + bI] = bm[bI]; feat[135 + bI] = br[bI]; }
        feat[143] = maxdif; feat[144] = maxdev; feat[145] = maxbc;
        double s = (double)bf;
        for (int j = 0; j < nf; j++) {
            double d = (double)sd[j];
            if (d < 1e-8) d = 1e-8;
            s += (double)w[j] * (feat[j] - (double)mu[j]) / d;
        }
        put_rec(stdout, s > 0.0 ? 1 : 0);
    }
    return 0;
}
```