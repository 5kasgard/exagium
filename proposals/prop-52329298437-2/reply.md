```hypothesis
Family: label-anofeat — a small set of interpretable anomaly features (robust spike score via median/MAD
residual, max first/second difference, half-window mean shift, and per-half 6-bin DFT magnitudes yielding
dominant-frequency mismatch and max relative power change) fed to a softmax logistic layer.
Why: the three injected anomaly types map directly onto these statistics — spikes dominate MAD-normalized
residuals and second differences, level shifts show as half-window mean differences, frequency changes as
DFT power/argmax differences between halves. A raw per-byte linear table must learn these shapes from data
with ~10% positives; explicit features should reach higher accuracy with only ~10 parameters, and inference
is O(d) arithmetic (no per-byte table of 256 floats), so ns/item should be far below label-linear too.
What would show it does not: if dev accuracy of anofeat is at or below the label-linear baseline even after
checking feature distributions on the tuning split (last 20% of train.in), the injected anomalies are not
captured by these statistics and the family should be dropped.
```

```python
"""label-anofeat: hand-crafted anomaly features + softmax logistic layer for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features (on v = byte*8/255 - 4): MAD-normalized max |v - median| (spike), max |d2v|/sd, max |dv|/sd,
|mean(h1)-mean(h2)|/sd (level shift), |argmax DFT1 - argmax DFT2| and max |P1-P2|/(P1+P2) over 6 low
frequencies per 32-sample half (frequency change), plus mu, sd, median, MAD. Standardized; full-batch
gradient descent, fixed iterations. Weights: int32 magic 0x31464641, nfeat D, C; float32 W[D][C], b[C]
with standardization folded in."""
import json, struct, sys

import numpy as np

ITERS, LR, L2 = 4000, 0.5, 1e-4
NF = 6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X * (8.0 / 255.0) - 4.0
    n = v.shape[0]
    mu = v.mean(1)
    sd = v.std(1) + 1e-9
    med = np.median(v, 1)
    mad = np.median(np.abs(v - med[:, None]), 1) * 1.4826 + 1e-9
    f_spike = np.abs((v - med[:, None]) / mad[:, None]).max(1)
    f_sd2 = np.abs(np.diff(v, 2, axis=1)).max(1) / sd
    f_df1 = np.abs(np.diff(v, 1, axis=1)).max(1) / sd
    h1, h2 = v[:, : v.shape[1] // 2], v[:, v.shape[1] // 2 :]
    f_shift = np.abs(h1.mean(1) - h2.mean(1)) / sd
    ang = -2j * np.pi * np.outer(np.arange(1, NF + 1), np.arange(v.shape[1] // 2)) / (v.shape[1] // 2)
    P1 = np.abs(h1 @ ang.T)
    P2 = np.abs(h2 @ ang.T)
    f_dom = np.abs(P1.argmax(1) - P2.argmax(1)).astype(np.float64)
    f_pdiff = (np.abs(P1 - P2) / (P1 + P2 + 1e-9)).max(1)
    return np.stack([f_spike, f_sd2, f_df1, f_shift, f_dom, f_pdiff, mu, sd, med, mad], 1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    D = F.shape[1]
    m, s = F.mean(0), F.std(0) + 1e-9
    Z = np.concatenate([(F - m) / s, np.ones((len(F), 1))], 1)
    W = np.zeros((D + 1, C))
    idx = np.arange(len(F))
    for t in range(ITERS):
        S = Z @ W
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        P[idx, y] -= 1.0
        G = Z.T @ P / len(F) + L2 * W
        W -= LR / (1.0 + t / 1000.0) * G
    Wb = W[:D] / s[:, None]
    bb = W[D] - (W[:D] * (m / s)[:, None]).sum(0)
    out = struct.pack("<4i", 0x31464641, D, C, 0)
    out += Wb.astype("<f4").tobytes() + bb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N — recomputes anomaly features per record and applies a
 * linear softmax layer. Weights: int32 magic 0x31464641, nfeat D, C, unused; float32 W[D][C], b[C]. */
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

static int dcmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

#define NF 6

static void feats(const unsigned char *xb, int d, double *f) {
    double *v = malloc(sizeof(double) * d);
    double *cp = malloc(sizeof(double) * d);
    for (int j = 0; j < d; j++) v[j] = xb[j] * (8.0 / 255.0) - 4.0;
    double mu = 0.0;
    for (int j = 0; j < d; j++) mu += v[j];
    mu /= d;
    double sd = 0.0;
    for (int j = 0; j < d; j++) { double e = v[j] - mu; sd += e * e; }
    sd = sqrt(sd / d) + 1e-9;
    memcpy(cp, v, sizeof(double) * d);
    qsort(cp, d, sizeof(double), dcmp);
    double med = (d % 2) ? cp[d / 2] : 0.5 * (cp[d / 2 - 1] + cp[d / 2]);
    for (int j = 0; j < d; j++) cp[j] = fabs(v[j] - med);
    qsort(cp, d, sizeof(double), dcmp);
    double mad = ((d % 2) ? cp[d / 2] : 0.5 * (cp[d / 2 - 1] + cp[d / 2])) * 1.4826 + 1e-9;
    double spike = 0.0, df1 = 0.0, df2 = 0.0;
    for (int j = 0; j < d; j++) {
        double a = fabs(v[j] - med) / mad;
        if (a > spike) spike = a;
        if (j >= 1) { a = fabs(v[j] - v[j - 1]) / sd; if (a > df1) df1 = a; }
        if (j >= 2) { a = fabs(v[j] - 2 * v[j - 1] + v[j - 2]) / sd; if (a > df2) df2 = a; }
    }
    int h = d / 2, m1 = 0, m2 = 0;
    double s1 = 0.0, s2 = 0.0;
    for (int j = 0; j < h; j++) { s1 += v[j]; s2 += v[h + j]; }
    double shift = fabs(s1 / h - s2 / h) / sd;
    double P1[NF], P2[NF];
    for (int k = 1; k <= NF; k++) {
        double r1 = 0, i1 = 0, r2 = 0, i2 = 0;
        for (int n = 0; n < h; n++) {
            double a = -2.0 * 3.14159265358979323846 * k * n / h;
            double c = cos(a), s = sin(a);
            r1 += v[n] * c; i1 += v[n] * s;
            r2 += v[h + n] * c; i2 += v[h + n] * s;
        }
        P1[k - 1] = sqrt(r1 * r1 + i1 * i1);
        P2[k - 1] = sqrt(r2 * r2 + i2 * i2);
        if (P1[k - 1] > P1[m1]) m1 = k - 1;
        if (P2[k - 1] > P2[m2]) m2 = k - 1;
    }
    double pdiff = 0.0;
    for (int k = 0; k < NF; k++) {
        double a = fabs(P1[k] - P2[k]) / (P1[k] + P2[k] + 1e-9);
        if (a > pdiff) pdiff = a;
    }
    f[0] = spike; f[1] = df2; f[2] = df1; f[3] = shift;
    f[4] = (double)(m1 > m2 ? m1 - m2 : m2 - m1); f[5] = pdiff;
    f[6] = mu; f[7] = sd; f[8] = med; f[9] = mad;
    free(v); free(cp);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464641) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], C = hd[2];
    if (D < 1 || D > 1024 || C < 1 || C > 256 || nw != 16 + 4L * ((long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 4), *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * D);
    double *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D * 0 + (int)k) { /* length checked below via d */ }
        /* d is not in the header; use record length itself */
        int d = (int)k;
        if (d < 8 || d % 2) { fprintf(stderr, "item %ld has unsupported length %u\n", i, k); return 3; }
        feats(xi, d, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < D; j++) s += f[j] * W[(long)j * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```