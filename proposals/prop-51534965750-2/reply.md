```hypothesis
Family: label-resid — sinusoid-residual features + logistic head. Each 64-sample window is
approximated by mean + sum of harmonics k=1..8 (least squares, exact via DFT since the basis is
orthogonal). Normal windows are a single low-frequency sinusoid plus small noise, so the residual
is tiny and smooth; all three anomaly types break that: a spike survives the fit as one huge
residual sample, a level shift leaves a step-shaped residual and a large half-to-half mean
difference, a frequency change leaves two-tone residual energy that the best single-harmonic
refit cannot remove. Features (residual RMS, max residual excess, max first difference, half
mean gap, harmonic amplitudes, best-single-harmonic residual) are standardized and fed to a
small logistic model trained with Adam on train.in. Falsification: if dev accuracy of this
family does not beat label-linear (or match it at much lower per-item cost, since inference is
~16 dot products of length 64 plus a 10-feature logistic head), the residual geometry does not
separate the anomaly types and the family should be dropped.
```

```python
"""label-resid: harmonic-residual features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 7, single thread)
Each window y (byte -> value via inverse of (v+4)/8*255) is fit by mean + sum_{k=1..K} a_k cos(2pi k t/d)
+ b_k sin(...) (exact least squares, orthogonal basis). Features: mean, residual RMS, residual max excess,
max |first difference|, |first-half mean - second-half mean|, harmonic amplitudes 1..3, max harmonic
amplitude, best single-harmonic residual RMS. Standardized; logistic regression (Adam) -> weights:
int32 magic 0x31534552, d, F, C=2; float32 mu[F], sd[F], W[F*C], b[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, EPOCHS = 7, 0.05, 1e-4, 64, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n = X.shape[1]
    t = np.arange(n, dtype=np.float64)
    y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    ang = 2.0 * math.pi * np.outer(t, np.arange(1, K + 1)) / n
    COS, SIN = np.cos(ang), np.sin(ang)                      # (n, K)
    yc = y - y.mean(axis=1, keepdims=True)
    a = yc @ COS * (2.0 / n)                                 # (n, K)
    b = yc @ SIN * (2.0 / n)
    yhat = y.mean(axis=1, keepdims=True) + a @ COS.T + b @ SIN.T
    r = y - yhat
    rms = np.sqrt((r * r).mean(axis=1))
    rmax = np.abs(r).max(axis=1)
    maxdiff = np.abs(np.diff(y, axis=1)).max(axis=1)
    half = np.abs(y[:, : n // 2].mean(axis=1) - y[:, n // 2:].mean(axis=1))
    amp = np.sqrt(a * a + b * b)                             # (n, K)
    yhat1 = y.mean(axis=1, keepdims=True) + (a[:, :, None] * COS[None] + b[:, :, None] * SIN[None])
    r1 = y[:, None, :] - yhat1                               # (n, K, n)
    single = np.sqrt((r1 * r1).mean(axis=2)).min(axis=1)     # best single-harmonic residual RMS
    return np.stack([y.mean(axis=1), rms, rmax - rms, maxdiff, half,
                     amp[:, 0], amp[:, 1], amp[:, 2], amp.max(axis=1), single], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    n = len(Z)
    Y = np.eye(C)[y]
    rng = np.random.default_rng(SEED)
    W = np.zeros((F.shape[1], C)); bias = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(bias); vb = np.zeros_like(bias)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], Y[idx]
            S = z @ W + bias
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            g = (P - yy) / len(idx)
            gW = z.T @ g + L2 * W; gb = g.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            bias -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31534552, d, F.shape[1], C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes the harmonic-residual features (see train.py) per record in double precision,
 * standardizes, applies the stored linear head, writes one byte per record (argmax, first wins).
 * Weights: int32 magic 0x31534552, d, F, C; float32 mu[F], sd[F], W[F*C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 8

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

static double COS64[64][K], SIN64[64][K];

static void feat(const unsigned char *xb, int d, double *fv) {
    double y[512];
    double mean = 0.0;
    for (int i = 0; i < d; i++) { y[i] = xb[i] * (8.0 / 255.0) - 4.0; mean += y[i]; }
    mean /= d;
    double a[K] = {0}, b[K] = {0};
    for (int i = 0; i < d; i++) {
        double yc = y[i] - mean;
        for (int k = 0; k < K; k++) { a[k] += yc * COS64[i][k]; b[k] += yc * SIN64[i][k]; }
    }
    for (int k = 0; k < K; k++) { a[k] *= 2.0 / d; b[k] *= 2.0 / d; }
    double sq = 0.0, rmax = 0.0, single[K];
    for (int k = 0; k < K; k++) single[k] = 0.0;
    for (int i = 0; i < d; i++) {
        double yh = mean;
        for (int k = 0; k < K; k++) yh += a[k] * COS64[i][k] + b[k] * SIN64[i][k];
        double r = y[i] - yh;
        sq += r * r;
        if (fabs(r) > rmax) rmax = fabs(r);
        for (int k = 0; k < K; k++) {
            double r1 = y[i] - (mean + a[k] * COS64[i][k] + b[k] * SIN64[i][k]);
            single[k] += r1 * r1;
        }
    }
    double rms = sqrt(sq / d);
    double maxdiff = 0.0;
    for (int i = 0; i + 1 < d; i++) { double dd = fabs(y[i + 1] - y[i]); if (dd > maxdiff) maxdiff = dd; }
    double h1 = 0.0, h2 = 0.0;
    for (int i = 0; i < d / 2; i++) h1 += y[i];
    for (int i = d / 2; i < d; i++) h2 += y[i];
    double half = fabs(h1 / (d / 2) - h2 / (d - d / 2));
    double bestsingle = 1e300, maxamp = 0.0;
    for (int k = 0; k < K; k++) {
        double s = sqrt(single[k] / d);
        if (s < bestsingle) bestsingle = s;
        double am = sqrt(a[k] * a[k] + b[k] * b[k]);
        if (am > maxamp) maxamp = am;
    }
    fv[0] = mean; fv[1] = rms; fv[2] = rmax - rms; fv[3] = maxdiff; fv[4] = half;
    fv[5] = sqrt(a[0] * a[0] + b[0] * b[0]);
    fv[6] = sqrt(a[1] * a[1] + b[1] * b[1]);
    fv[7] = sqrt(a[2] * a[2] + b[2] * b[2]);
    fv[8] = maxamp; fv[9] = bestsingle;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *wd = (float *)slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wd, "RES1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[3];
    memcpy(hd, (unsigned char *)wd + 4, 12);
    int d = hd[0], F = hd[1], C = hd[2];
    if (d < 2 || d > 4096 || F != 10 || C != 2 ||
        nw != 16L + 4L * (2 * F + (long)F * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    for (int i = 0; i < d; i++)
        for (int k = 0; k < K; k++) {
            double ang = 2.0 * M_PI * (k + 1) * i / d;
            COS64[i][k] = cos(ang); SIN64[i][k] = sin(ang);
        }
    const float *mu = wd + 4, *sd = mu + F, *W = sd + F, *bias = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[16], sc[2];
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feat(xi, d, fv);
        for (int c = 0; c < C; c++) {
            double s = bias[c];
            for (int j = 0; j < F; j++) s += W[(long)j * C + c] * (float)((fv[j] - mu[j]) / sd[j]);
            sc[c] = s;
        }
        out = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[out]) out = (unsigned char)c;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```