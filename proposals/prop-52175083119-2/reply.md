```hypothesis
Family: label-deriv — logistic regression over engineered temporal features (z-scored samples, first and second differences, plus 8 anomaly-shaped scalars: max|z|, max|d1|, max|d2|, late-minus-early mean shift, mean|d1|, range, std, half-wise d1 imbalance), with class weighting for the 9.5% positive rate.
Why: the three injected anomaly types (spike, level shift, frequency change) are all local-structure events; first/second differences isolate spikes and frequency changes directly, and the mean-shift scalar isolates level shifts, while raw-byte logistic (label-linear) must learn them indirectly from per-byte tables with no notion of order. Feature standardization keeps the linear model well-conditioned.
Cost: ~196 floats per item, a few hundred instructions — cheaper per item than a 1-hidden-layer net, similar to label-linear.
Falsification: if dev accuracy of label-deriv does not exceed label-linear's (and its ns/item is not lower when matching), the engineered features add nothing beyond raw bytes and the family should be dropped.
```
```python
"""label-deriv: logistic regression over engineered temporal features for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte record: z-scored samples (64), first differences (63), second differences (62), and
8 scalars (max|z|, max|d1|, max|d2|, mean(z[32:])-mean(z[:32]), mean|d1|, max-min, std(z), second-half
mean|d1| minus first-half mean|d1|). All features standardized with train statistics (stored in weights).
Weighted logistic regression (positive class reweighted) with Adam, L2, minibatch 64.
Weights: int32 magic 0x44455231, nF, 0, 0; float32 mu[64], sd[64], fmu[nF], fsd[nF], w[nF], b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, WPOS_MAX = 1, 3e-2, 1e-4, 64, 400000, 200, 4.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X, mu, sd):
    Z = (X.astype(np.float64) - mu) / sd
    d1 = np.diff(Z, axis=1)
    d2 = np.diff(d1, axis=1)
    a = np.abs(d1)
    scal = np.stack([
        np.abs(Z).max(axis=1),
        a.max(axis=1),
        np.abs(d2).max(axis=1),
        Z[:, 32:].mean(axis=1) - Z[:, :32].mean(axis=1),
        a.mean(axis=1),
        Z.max(axis=1) - Z.min(axis=1),
        Z.std(axis=1),
        a[:, 32:].mean(axis=1) - a[:, :32].mean(axis=1),
    ], axis=1)
    return np.concatenate([Z, d1, d2, scal], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1.0
    F = features(X, mu, sd)
    nf = F.shape[1]
    fmu, fsd = F.mean(axis=0), F.std(axis=0)
    fsd[fsd == 0] = 1.0
    Z = ((F - fmu) / fsd).astype(np.float32)

    w1 = min(WPOS_MAX, (n - y.sum()) / max(1.0, float(y.sum())))
    cw = np.where(y == 1, w1, 1.0).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W = np.zeros(nf, np.float32)
    b = 0.0
    mW, vW, mb, vb = 0.0, 0.0, 0.0, 0.0
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], cw[idx]
            sc = z @ W + b
            # sigmoid
            p = 1.0 / (1.0 + np.exp(-sc.astype(np.float64)))
            g = ((p - yy) * ww).astype(np.float32)
            gw = (z * g[:, None]).sum(axis=0) / ww.sum() + L2 * W
            gb = g.sum() / ww.sum()
            t += 1
            mW = 0.9 * mW + 0.1 * gw; vW = 0.999 * vW + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x44455231, nf, 0, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-deriv infer: ./infer weights.bin in.rec N
 * Recomputes the engineered temporal features and applies the stored linear model.
 * Weights: int32 magic 0x44455231, nF, 0, 0; float32 mu[64], sd[64], fmu[nF], fsd[nF], w[nF], b. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

#define D 64

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44455231) { fprintf(stderr, "bad weights\n"); return 3; }
    long nf = hd[1];
    if (nf != 64 + 63 + 62 + 8 || nw != 16 + 4L * (2 * D + 3 * nf + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + D, *fmu = sd + D, *fsd = fmu + nf;
    const float *W = fsd + nf, *bp = W + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double z[D], d1[D - 1], d2[D - 2], f[64 + 63 + 62 + 8];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int j = 0; j < D; j++) z[j] = ((double)xi[j] - mu[j]) / sd[j];
        for (int j = 0; j < D - 1; j++) d1[j] = z[j + 1] - z[j];
        for (int j = 0; j < D - 2; j++) d2[j] = d1[j + 1] - d1[j];
        double mxz = 0, mxd1 = 0, mxd2 = 0, mzd = 0, mzd2 = 0, mnz = z[0], mxzv = z[0], meanz = 0;
        double ad1e = 0, ad1l = 0, sumsq = 0;
        for (int j = 0; j < D; j++) {
            double a = fabs(z[j]); if (a > mxz) mxz = a;
            if (z[j] < mnz) mnz = z[j]; if (z[j] > mxzv) mxzv = z[j];
            meanz += z[j]; sumsq += z[j] * z[j];
        }
        meanz /= D;
        for (int j = 0; j < D - 1; j++) {
            double a = fabs(d1[j]); if (a > mxd1) mxd1 = a;
            if (j < D - 1 - 32) ad1e += a; else ad1l += a;
        }
        ad1e /= 32.0; ad1l /= (double)(D - 1 - 32);
        for (int j = 0; j < D - 2; j++) { double a = fabs(d2[j]); if (a > mxd2) mxd2 = a; }
        double mzl = 0, mze = 0;
        for (int j = 0; j < 32; j++) { mze += z[j]; mzl += z[j + 32]; }
        double var = sumsq / D - meanz * meanz; if (var < 0) var = 0;
        long o = 0;
        for (int j = 0; j < D; j++) f[o++] = z[j];
        for (int j = 0; j < D - 1; j++) f[o++] = d1[j];
        for (int j = 0; j < D - 2; j++) f[o++] = d2[j];
        f[o++] = mxz; f[o++] = mxd1; f[o++] = mxd2;
        f[o++] = mzl / 32.0 - mze / 32.0; f[o++] = ad1e;
        f[o++] = mxzv - mnz; f[o++] = sqrt(var); f[o++] = ad1l - ad1e;
        double sc = *bp;
        for (long j = 0; j < nf; j++) sc += W[j] * ((f[j] - fmu[j]) / fsd[j]);
        unsigned char out = sc > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```