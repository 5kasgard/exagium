```hypothesis
Family: label-tsfeat — hand-crafted time-series features (peak residual over a 5-point moving average, second-largest residual, head/tail mean shift, half-window zero-crossing-rate change, high-frequency second-difference energy, raw std) feeding a class-weighted softmax logistic layer.
Why: the anomalies are generative outliers (isolated spike, level shift, frequency change), each of which is nearly a linear separator in these features, while the normal class is a smooth noisy sinusoid with low residual/second-difference energy. A per-byte linear model on raw bytes must learn sinusoid shapes from scratch; these features expose the anomaly signatures directly, so a small trained head should beat label-linear at far lower inference cost (a handful of arithmetic ops per item, no 64x256 table lookups).
Training is deterministic full-batch Adam on the train split; features are computed identically in numpy (float64) and C (double), so the two implementations agree.
Falsification: if dev accuracy of this family is not above label-linear's on the same split (or at least equal at clearly lower ns/item), the features do not separate the anomaly types and the family should be dropped.
```

```python
"""label-tsfeat: hand-crafted time-series features + class-weighted softmax logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (per 64-sample window, float64 both here and in infer.c):
  f1 max|x-MA5|/sd, f2 2nd-largest |x-MA5|/sd, f3 (mean tail16 - mean head16)/sd,
  f4 zc-rate(last32)-zc-rate(first32) about the mean, f5 sum|second difference|/sd, f6 sd.
Weights: int32 magic 0x31525446, nfeat F, C; float32 fmu[F], fsd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

STEPS, LR = 3000, 0.1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    Xd = X.astype(np.float64)
    n, d = Xd.shape
    mu = Xd.mean(1)
    sd = np.sqrt(((Xd - mu[:, None]) ** 2).mean(1))
    s = sd + 1e-12
    offs = np.clip(np.arange(d)[:, None] + np.arange(-2, 3)[None, :], 0, d - 1)
    ma = Xd[:, offs].mean(2)
    r = np.abs(Xd - ma)
    f1 = r.max(1) / s
    f2 = np.sort(r, 1)[:, -2] / s
    f3 = (Xd[:, 48:].mean(1) - Xd[:, :16].mean(1)) / s
    sg = np.sign(Xd - mu[:, None])
    zc1 = (sg[:, :31] * sg[:, 1:32] < 0).sum(1) / 31.0
    zc2 = (sg[:, 32:63] * sg[:, 33:] < 0).sum(1) / 31.0
    f4 = zc2 - zc1
    d2 = Xd[:, 2:] - 2.0 * Xd[:, 1:-1] + Xd[:, :-2]
    f5 = np.abs(d2).sum(1) / s
    f6 = sd
    return np.stack([f1, f2, f3, f4, f5, f6], 1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = feats(X)
    fm, fs = F.mean(0), F.std(0) + 1e-9
    Z = (F - fm) / fs
    n = len(y)
    cw = np.array([n / (C * max(1, (y == c).sum())) for c in range(C)])
    wc = cw[y]
    W = np.zeros((F.shape[1], C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = (P - Y) * wc[:, None]
        G /= wc.sum()
        gW, gb = Z.T @ G, G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x31525446, F.shape[1], C)
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat: ./infer weights.bin in.rec N
 * Recomputes the 6 time-series features per 64-byte window (identical arithmetic to train.py,
 * in double), standardizes, scores with softmax weights, outputs the argmax class byte.
 * Weights: int32 magic 0x31525446, F, C; float32 fmu[F], fsd[F], W[F][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define MAXF 64

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double featF, featB; /* scratch not used; features returned via array */

static void features(const unsigned char *xb, double *fv, int F) {
    double x[D], ma[D], r[D], d2;
    double mu = 0.0, sd = 0.0, s;
    int i, j;
    for (i = 0; i < D; i++) { x[i] = (double)xb[i]; mu += x[i]; }
    mu /= D;
    for (i = 0; i < D; i++) sd += (x[i] - mu) * (x[i] - mu);
    sd = sqrt(sd / D);
    s = sd + 1e-12;
    for (i = 0; i < D; i++) {
        double sum = 0.0;
        for (j = -2; j <= 2; j++) {
            int q = i + j; if (q < 0) q = 0; if (q > D - 1) q = D - 1;
            sum += x[q];
        }
        ma[i] = sum / 5.0;
        r[i] = fabs(x[i] - ma[i]);
    }
    double m1 = 0.0, m2 = 0.0;
    double big = -1.0, second = -1.0;
    for (i = 0; i < D; i++) {
        if (r[i] > big) { second = big; big = r[i]; }
        else if (r[i] > second) second = r[i];
    }
    for (i = 0; i < 16; i++) m1 += x[i];
    for (i = 48; i < 64; i++) m2 += x[i];
    m1 /= 16.0; m2 /= 16.0;
    int z1 = 0, z2 = 0;
    for (i = 0; i < 31; i++) {
        double a = x[i] - mu, b = x[i + 1] - mu;
        if ((a > 0) - (a < 0)) { if (a * b < 0) z1++; }
        a = x[32 + i] - mu; b = x[33 + i] - mu;
        if ((a > 0) - (a < 0)) { if (a * b < 0) z2++; }
    }
    double hfe = 0.0;
    for (i = 2; i < D; i++) {
        d2 = x[i] - 2.0 * x[i - 1] + x[i - 2];
        hfe += fabs(d2);
    }
    (void)featF; (void)featB;
    fv[0] = big / s;
    fv[1] = second / s;
    fv[2] = (m2 - m1) / s;
    fv[3] = (z2 - z1) / 31.0;
    fv[4] = hfe / s;
    fv[5] = sd;
    if (F != 6) { /* pad zeros if weights carry more features */
        for (i = 6; i < F; i++) fv[i] = 0.0;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]);
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x46 || wb[1] != 0x54 || wb[2] != 0x52 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (F < 1 || F > MAXF || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fmu = (const float *)(wb + 12);
    const float *fsd = fmu + F;
    const float *W = fsd + F;
    const float *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[MAXF], sc[256];
    unsigned char cls = 0;
    long pos = 0;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(x + pos + 4, fv, F);
        pos += 4 + k;
        for (int c = 0; c < C; c++) {
            double v = b[c];
            for (int j = 0; j < F; j++)
                v += (double)W[(long)j * C + c] * ((fv[j] - (double)fmu[j]) / (double)fsd[j]);
            sc[c] = v;
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = c;
        cls = (unsigned char)best;
        put_rec(stdout, &cls, 1);
    }
    free(wb); free(x);
    return 0;
}
```