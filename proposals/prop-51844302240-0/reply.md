```hypothesis
Family: label-anofeat — a fixed anomaly-feature extractor plus a linear classifier. The three anomaly
types are defined by interpretable statistics (spike = one extreme point; level shift = first-half vs
second-half mean; frequency change = second-difference / autocorrelation energy). Hand-built features
that measure exactly these should separate the classes far better than 64 raw ordinal bytes fed to a
generic linear/MLP table model, while inference is O(d) float math with no per-byte tables.
Model: 12 robust features (mean, std, robust max z via median/MAD, max |first diff|, half-mean split
normalized by std, mean/max |second diff|, diff-variance ratio, outlier fraction, skew, kurtosis),
z-scored by training stats, multinomial logistic regression trained by deterministic full-batch Adam
in numpy. Export: float32 mu/sd/W/b; infer.c recomputes features in C (libc/libm only).
Failure mode: if the dev accuracy does not beat the label-linear table baseline (or its linear
features already capture the same signal), the family is not pulling its weight and should be dropped.
```

```python
"""label-anofeat: hand-crafted anomaly statistics + linear softmax classifier.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, full-batch, seed 1)
Features are computed from the decoded signal y = x*8/255 - 4 and z-scored with training stats.
Weights file: int32 magic 0x414E4F31, int32 F, int32 C, float32 mu[F], sd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

F_SEED, STEPS, LR, L2 = 1, 4000, 0.05, 1e-3
MAGIC = 0x414E4F31
EPS = 1e-9


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) uint8 -> (n, 12) float64 feature matrix
    Y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = Y.shape
    med = np.median(Y, axis=1, keepdims=True)
    r = Y - med
    mad = np.median(np.abs(r), axis=1, keepdims=True) + EPS
    z = r / mad
    sd = Y.std(axis=1, keepdims=True) + EPS
    m1 = Y[:, : d // 2].mean(axis=1, keepdims=True)
    m2 = Y[:, d // 2:].mean(axis=1, keepdims=True)
    d1 = np.abs(np.diff(Y, axis=1))
    d2 = np.abs(np.diff(Y, 2, axis=1))
    mu = Y.mean(axis=1, keepdims=True)
    rc = Y - mu
    feats = [
        mu,                                   # 1 mean level
        sd,                                   # 2 std
        np.abs(z).max(axis=1, keepdims=True), # 3 max robust z (spike)
        d1.max(axis=1, keepdims=True),        # 4 max first difference (spike)
        np.abs(m1 - m2) / sd,                 # 5 level shift
        d2.mean(axis=1, keepdims=True),       # 6 mean |second diff| (freq)
        d2.max(axis=1, keepdims=True),        # 7 max |second diff| (freq)
        d1.var(axis=1, keepdims=True) / (sd * sd),  # 8 diff-variance ratio (freq)
        (np.abs(z) > 4.0).mean(axis=1, keepdims=True),  # 9 outlier fraction
        (rc ** 3).mean(axis=1, keepdims=True) / sd ** 3,  # 10 skew
        (rc ** 4).mean(axis=1, keepdims=True) / sd ** 4,  # 11 kurtosis
        np.median(np.abs(d1), axis=1, keepdims=True) + EPS,  # 12 median |first diff|
    ]
    return np.concatenate(feats, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    A = features(X)
    n, F = A.shape
    mu, sd = A.mean(axis=0), A.std(axis=0) + EPS
    Z = (A - mu) / sd
    W = np.zeros((C, F), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Yv = np.zeros((n, C)); Yv[np.arange(n), y] = 1.0
    for t in range(1, STEPS + 1):
        S = Z @ W.T + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Yv) / n
        gW = G.T @ Z + L2 * W
        gb = G.sum(axis=0)
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat inference: ./infer weights.bin in.rec N
 * Recomputes the 12 anomaly features in C, z-scores them with stored stats, linear softmax, argmax
 * (first max wins). Output: one byte per record. Weights file: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 12
#define EPS 1e-9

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmpd);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void features(const unsigned char *x, int d, double *f) {
    double y[64], r[64], az[64], d1[63], d2[62], tmp[64];
    for (int i = 0; i < d; i++) y[i] = x[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < d; i++) tmp[i] = y[i];
    double med = median(tmp, d);
    double mu = 0.0; for (int i = 0; i < d; i++) mu += y[i]; mu /= d;
    double va = 0.0; for (int i = 0; i < d; i++) va += (y[i] - mu) * (y[i] - mu); va /= d;
    double sd = sqrt(va) + EPS;
    for (int i = 0; i < d; i++) r[i] = y[i] - med;
    for (int i = 0; i < d; i++) tmp[i] = fabs(r[i]);
    double mad = median(tmp, d) + EPS;
    double maz = 0.0, out_frac = 0.0, skew = 0.0, kurt = 0.0;
    for (int i = 0; i < d; i++) {
        az[i] = fabs(r[i] / mad);
        if (az[i] > maz) maz = az[i];
        if (az[i] > 4.0) out_frac += 1.0 / d;
        double t = (y[i] - mu) / sd;
        skew += t * t * t / d; kurt += t * t * t * t / d;
    }
    for (int i = 0; i + 1 < d; i++) d1[i] = fabs(y[i + 1] - y[i]);
    for (int i = 0; i + 2 < d; i++) d2[i] = fabs(y[i + 2] - 2.0 * y[i + 1] + y[i]);
    double md1 = 0.0, maxd1 = 0.0, v1 = 0.0, md2 = 0.0, maxd2 = 0.0;
    int n1 = d - 1, n2 = d - 2;
    for (int i = 0; i < n1; i++) { md1 += d1[i] / n1; if (d1[i] > maxd1) maxd1 = d1[i]; }
    for (int i = 0; i < n1; i++) v1 += (d1[i] - md1) * (d1[i] - md1); v1 /= n1;
    for (int i = 0; i < n2; i++) { md2 += d2[i] / n2; if (d2[i] > maxd2) maxd2 = d2[i]; }
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < d / 2; i++) m1 += y[i]; m1 /= (d / 2);
    for (int i = d / 2; i < d; i++) m2 += y[i]; m2 /= (d - d / 2);
    f[0] = mu;                       f[1] = sd;
    f[2] = maz;                      f[3] = maxd1;
    f[4] = fabs(m1 - m2) / sd;       f[5] = md2;
    f[6] = maxd2;                    f[7] = v1 / (sd * sd);
    f[8] = out_frac;                 f[9] = skew;
    f[10] = kurt;                    f[11] = md1 + EPS;
}

static float getf(const unsigned char *b) {
    uint32_t u = b[0] | b[1] << 8 | b[2] << 16 | (uint32_t)b[3] << 24;
    float f; memcpy(&f, &u, 4); return f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = w[0] | w[1] << 8 | w[2] << 16 | (int32_t)w[3] << 24;
    int32_t F = w[4] | w[5] << 8 | w[6] << 16 | (int32_t)w[7] << 24;
    int32_t C = w[8] | w[9] << 8 | w[10] << 16 | (int32_t)w[11] << 24;
    if (magic != 0x414E4F31 || F != NF || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 12L + 4L * (2 * F + (long)C * F + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *mu = w + 12, *sd = mu + 4 * F;
    const unsigned char *W = sd + 4 * F, *b = W + 4L * C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], s[256];
    unsigned char best = 0, out[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64 || k < 3) { fprintf(stderr, "item %ld has %u bytes\n", i, k); return 3; }
        features(xi, (int)k, f);
        for (int c = 0; c < C; c++) {
            double sc = getf(b + 4L * c);
            for (int j = 0; j < NF; j++)
                sc += getf(W + (4L * c + j) * 4) * ((f[j] - getf(mu + 4L * j)) / getf(sd + 4L * j));
            s[c] = sc;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        out[0] = best;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```