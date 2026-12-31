```hypothesis
Family: "label-featlog" — feature-engineered logistic regression for 64-sample anomaly windows.
Instead of raw bytes, train a 2-class logistic model on deterministic physical features: dequantized
signal, first differences, absolute first differences, max |diff|, half-window means/stds, half-mean
gap, and the 8 lowest DFT magnitudes (frequency change detector). An injected spike/level shift/
frequency change moves these features far off the normal sinusoid manifold, so a linear model on
them should separate classes much better than label-linear's per-byte tables, which cannot see
temporal structure except through learned byte-position interactions. Features are standardized
with training stats (stored in weights), trained full-batch Adam (zero init, no RNG → byte-stable),
with an argmax bias correction so the decision threshold equals the training positive rate (~0.095).
Cost: ~200 dot products + 8 Goertzel bins per item, far below any MLP. Failure evidence: dev
accuracy at or below the label-linear baseline would show the handcrafted features add nothing.
```

```python
"""label-featlog: feature-engineered logistic regression for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features (double): dequantized samples v[64], first diffs d1[63], |d1|[63], max|d1|,
mean(d1), half-mean gap, rfft |X_k|/64 for k=1..8, half stds. Standardized with train
mu/sd, softmax (2 classes), full-batch Adam, L2. Weights file:
int32 magic 0x414E4631, int32 d, int32 F, then float64 mu[F], sd[F], w[F][2], b[2].
Bias of class 1 is shifted by log((1-r)/r) so argmax == "p >= train positive rate"."""
import json, math, struct, sys

import numpy as np

ITERS, LR, L2 = 2000, 0.08, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = (X.astype(np.float64) + 0.5) * (8.0 / 255.0) - 4.0
    d1 = np.diff(v, axis=1)
    ad1 = np.abs(d1)
    gap = v[:, 32:].mean(1) - v[:, :32].mean(1)
    s1 = v[:, :32].std(1)
    s2 = v[:, 32:].std(1)
    mags = np.abs(np.fft.rfft(v, axis=1))[:, 1:9] / 64.0
    return np.concatenate(
        [v, d1, ad1, ad1.max(1)[:, None], d1.mean(1)[:, None], gap[:, None],
         mags, s1[:, None], s2[:, None]], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Z = feats(X)
    n, F = Z.shape
    mu = Z.mean(0)
    sd = Z.std(0)
    sd[sd == 0] = 1.0
    Zs = (Z - mu) / sd
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((F, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Zs @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Zs.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    r = max(min(y.mean(), 0.999), 0.001)
    b[1] += math.log((1 - r) / r)
    out = struct.pack("<3i", 0x414E4631, X.shape[1], F)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog infer: ./infer weights.bin in.rec N
 * Recomputes the engineered features in double, standardizes, argmax over 2 classes.
 * Format (see train.py): int32 magic,d,F; float64 mu[F], sd[F], w[F][2], b[2]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define F_TOTAL 203 /* 64 + 63 + 63 + 1 + 1 + 1 + 8 + 1 + 1 */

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

static double cs[9][D], sn[9][D];

static void features(const unsigned char *xb, double *z) {
    double v[D], mean = 0.0;
    for (int j = 0; j < D; j++) { v[j] = ((double)xb[j] + 0.5) * (8.0 / 255.0) - 4.0; mean += v[j] / D; }
    (void)mean;
    int o = 0;
    for (int j = 0; j < D; j++) z[o++] = v[j];
    double d1[D - 1], ad1max = 0.0, d1sum = 0.0;
    for (int j = 0; j < D - 1; j++) {
        d1[j] = v[j + 1] - v[j];
        double a = fabs(d1[j]);
        if (a > ad1max) ad1max = a;
        d1sum += d1[j];
        z[o++] = d1[j];
    }
    for (int j = 0; j < D - 1; j++) z[o++] = fabs(d1[j]);
    z[o++] = ad1max;
    double d1mean = d1sum / (D - 1);
    z[o++] = d1mean;
    double m1 = 0.0, m2 = 0.0;
    for (int j = 0; j < D / 2; j++) { m1 += v[j] / (D / 2); m2 += v[D / 2 + j] / (D / 2); }
    z[o++] = m2 - m1;
    for (int k = 1; k <= 8; k++) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j < D; j++) { re += v[j] * cs[k][j]; im -= v[j] * sn[k][j]; }
        z[o++] = sqrt(re * re + im * im) / D;
    }
    double q1 = 0.0, q2 = 0.0;
    for (int j = 0; j < D / 2; j++) { double a = v[j] - m1; q1 += a * a; double b2 = v[D / 2 + j] - m2; q2 += b2 * b2; }
    z[o++] = sqrt(q1 / (D / 2));
    z[o++] = sqrt(q2 / (D / 2));
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    for (int k = 1; k <= 8; k++)
        for (int j = 0; j < D; j++) {
            cs[k][j] = cos(2.0 * M_PI * k * j / D);
            sn[k][j] = sin(2.0 * M_PI * k * j / D);
        }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    double *wd = (double *)slurp(argv[1], &nw);
    int32_t magic, d, F;
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wd, 4); memcpy(&d, (char *)wd + 4, 4); memcpy(&F, (char *)wd + 8, 4);
    if (magic != 0x414E4631 || d != D || F != F_TOTAL ||
        nw != 12L + 8L * (3L * F + 2L * F + 2L)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = wd + 3, *sd = mu + F, *W = sd + F, *b = W + 2L * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *z = malloc(sizeof(double) * F), sc[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, z);
        for (int c = 0; c < 2; c++) sc[c] = b[c];
        for (int f = 0; f < F; f++) {
            double zf = (z[f] - mu[f]) / sd[f];
            sc[0] += zf * W[2L * f];
            sc[1] += zf * W[2L * f + 1];
        }
        unsigned char best = sc[1] > sc[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```