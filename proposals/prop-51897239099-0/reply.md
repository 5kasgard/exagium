```hypothesis
Family: label-featlog — robust temporal-feature logistic regression. Instead of learning on raw bytes, train.py fits per-position mean/std on the training windows, forms standardized residuals r_j, plus first differences, summary statistics (max/mean |r|, max/mean/std |diff|, half-window means), standardizes these features, and trains a class-weighted softmax logistic regression (Adam, fixed seed). Rationale: anomalies are defined by local temporal structure — a spike is one huge residual, a level shift is sustained offset (half-window means), a frequency change shows large first differences — so hand features should separate classes with far fewer parameters than a raw-byte table, improving dev accuracy over label-linear at similar or lower inference cost (one 134-dot product vs. 64 table lookups). Falsification: if dev accuracy of label-featlog does not exceed label-linear's on the 2000-item dev split (or costs no less per item), the hypothesis fails.
```

```python
"""label-featlog: robust temporal-feature logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Pipeline: per-position mean/std -> standardized residuals r, first differences d, summary stats
(max/mean |r|, max/mean/std |d|, mean of first/second half of r); features are standardized with
training statistics; class-weighted softmax logistic regression via Adam (LR 3e-2, L2 1e-4,
minibatch 64, 400 epochs).
Weights format: int32 magic 0x31524546 ("FER1"), d, nf, C; float32 mu[d], sd[d], fmu[nf], fsd[nf],
W[nf][C] row-major, b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 3e-2, 1e-4, 64, 400
MAGIC = 0x31524546


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    """Returns (mu[d], sd[d], F[n, nf]) — must match infer.c exactly."""
    x = X.astype(np.float64)
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    r = (x - mu) / sd
    abr = np.abs(r)
    d = np.diff(r, axis=1)
    ad = np.abs(d)
    cols = [r,
            abr.max(axis=1, keepdims=True), abr.mean(axis=1, keepdims=True),
            d,
            ad.max(axis=1, keepdims=True), ad.mean(axis=1, keepdims=True), ad.std(axis=1, keepdims=True),
            r[:, :32].mean(axis=1, keepdims=True), r[:, 32:].mean(axis=1, keepdims=True)]
    return mu, sd, np.concatenate(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    mu, sd, F = feats(X)
    fmu = F.mean(axis=0)
    fsd = F.std(axis=0)
    fsd[fsd == 0] = 1.0
    Z = ((F - fmu) / fsd).astype(np.float32)
    nf = Z.shape[1]

    counts = np.bincount(y, minlength=C).astype(np.float64)
    cw = (n / (C * np.maximum(counts, 1.0))).astype(np.float32)  # class weights
    sw = cw[y]
    sw /= sw.mean()

    rng = np.random.default_rng(SEED)
    W = np.zeros((nf, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, w = Z[idx], y[idx], sw[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= w[:, None]
            P /= w.sum()
            gW = z.T @ P + (L2 * W).astype(np.float32)
            gb = P.sum(axis=0)
            t += 1
            for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, d, nf, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N
 * Reads weights from train.py (magic FER1), recomputes the temporal features of each 64-byte
 * record, and writes the argmax class byte for each of the N records. libc/libm only. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31524546) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nf = hd[2], C = hd[3];
    if (d != 64 || nf < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * d + 3L * nf + (long)nf * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *fmu = sd + d;
    const float *fsd = fmu + nf;
    const float *W = fsd + nf;
    const float *b = W + (long)nf * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double r[64], dr[63], F[200];
    if (nf > 200) { fprintf(stderr, "too many features\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) r[j] = ((double)xi[j] - mu[j]) / sd[j];
        double amax = 0, asum = 0;
        for (int j = 0; j < d; j++) { double a = fabs(r[j]); if (a > amax) amax = a; asum += a; }
        double dmax = 0, dsum = 0, dsum2 = 0;
        for (int j = 0; j < d - 1; j++) {
            dr[j] = r[j + 1] - r[j];
            double a = fabs(dr[j]);
            if (a > dmax) dmax = a;
            dsum += a; dsum2 += a * a;
        }
        double dmean = dsum / (d - 1);
        double dstd = sqrt(dsum2 / (d - 1) - dmean * dmean);
        double lmean = 0, rmean = 0;
        for (int j = 0; j < d / 2; j++) lmean += r[j];
        for (int j = d / 2; j < d; j++) rmean += r[j];
        lmean /= d / 2; rmean /= d / 2;
        int p = 0;
        for (int j = 0; j < d; j++) F[p++] = r[j];
        F[p++] = amax; F[p++] = asum / d;
        for (int j = 0; j < d - 1; j++) F[p++] = dr[j];
        F[p++] = dmax; F[p++] = dmean; F[p++] = dstd;
        F[p++] = lmean; F[p++] = rmean;
        if (p != nf) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        double best = 0; unsigned char bi = 0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < nf; j++) s += ((F[j] - fmu[j]) / fsd[j]) * W[(long)j * C + c];
            if (c == 0 || s > best) { best = s; bi = (unsigned char)c; }
        }
        put_rec(stdout, &bi, 1);
    }
    return 0;
}
```