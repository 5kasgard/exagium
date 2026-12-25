```hypothesis
Family: label-afeat (anomaly feature extractor + linear head). Instead of learning byte lookup tables,
we extract 8 interpretable time-series features per 64-sample window: residual RMS and max residual
after removing the best single sinusoid (catches spikes), second-half minus first-half mean (catches
level shifts), disagreement between the dominant DFT frequency of each half (catches frequency changes),
dominant-to-average amplitude ratio, max first/second difference, and the dominant frequency index.
These match the card's three injected anomaly types directly, so a single linear classifier on
standardized features should beat the 64*256-parameter table learner of label-linear, which must
discover these shapes from raw bytes. Risk: if the sinusoid/DFT features mismatch the generator
(e.g. anomaly energy hides in harmonics), dev accuracy will sit near or below label-linear's; that
outcome falsifies the family. Training is closed-form-style GD on precomputed features, so both
train cost and per-item inference cost are tiny.
```

```python
"""Anomaly feature logistic (label-afeat): 8 DFT/residual features per 64-byte window + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Weights format: int32 magic 0x31414546, int32 nfeat, int32 d; then float64 mu[nfeat], sd[nfeat], w[nfeat], b."""
import json, struct, sys

import numpy as np

N, K, NF, MAGIC = 64, 16, 8, 0x31414546


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = V.shape[0]
    ang = 2.0 * np.pi * np.outer(np.arange(1, K + 1), np.arange(N)) / N
    cs, sn = np.cos(ang), np.sin(ang)
    Ck, Sk = V @ cs.T, V @ sn.T
    R = np.hypot(Ck, Sk)
    kb = R.argmax(1)
    ar = np.arange(n)
    ang2 = 2.0 * np.pi * np.outer(np.arange(1, K + 1), np.arange(N // 2)) / (N // 2)
    cs2, sn2 = np.cos(ang2), np.sin(ang2)
    k1 = np.hypot(V[:, :32] @ cs2.T, V[:, :32] @ sn2.T).argmax(1)
    k2 = np.hypot(V[:, 32:] @ cs2.T, V[:, 32:] @ sn2.T).argmax(1)
    recon = mean = V.mean(1, keepdims=True)
    recon = mean + (2.0 / N) * (Ck[ar, kb][:, None] * cs[kb] + Sk[ar, kb][:, None] * sn[kb])
    resid = V - recon
    return np.stack([
        np.sqrt((resid ** 2).mean(1)),
        np.abs(resid).max(1),
        V[:, 32:].mean(1) - V[:, :32].mean(1),
        np.abs(k1 - k2).astype(np.float64),
        R[ar, kb] / R.mean(1),
        np.abs(np.diff(V, axis=1)).max(1),
        np.abs(np.diff(V, 2, axis=1)).max(1),
        kb.astype(np.float64),
    ], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, N)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = np.hstack([(F - mu) / sd, np.ones((len(F), 1))])
    w = np.zeros(NF + 1)
    for _ in range(4000):  # full-batch logistic GD, deterministic
        p = 1.0 / (1.0 + np.exp(-Z @ w))
        w -= 0.5 * (Z.T @ (p - y)) / len(y)
    out = struct.pack("<3i", MAGIC, NF, N)
    out += np.concatenate([mu, sd, w[:NF], w[NF:]]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Anomaly feature logistic: ./infer weights.bin in.rec N
 * 8 DFT/residual features per 64-byte window, standardized, linear score; byte 1 if score > 0.
 * Weights: int32 magic 0x31414546, int32 nfeat, int32 d; float64 mu[nf], sd[nf], w[nf], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 64
#define K 16
#define NF 8
#define MAGIC 0x31414546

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

static double cs[K][N], sn[K][N], cs2[K][N / 2], sn2[K][N / 2];

static void init_tables(void) {
    for (int k = 0; k < K; k++)
        for (int i = 0; i < N; i++) {
            double a = 2.0 * M_PI * (k + 1) * i / N;
            cs[k][i] = cos(a); sn[k][i] = sin(a);
            if (i < N / 2) {
                double a2 = 2.0 * M_PI * (k + 1) * i / (N / 2);
                cs2[k][i] = cos(a2); sn2[k][i] = sin(a2);
            }
        }
}

static void features(const unsigned char *xb, const double *mu, const double *sd, double *f) {
    double V[N];
    for (int j = 0; j < N; j++) V[j] = xb[j] * (8.0 / 255.0) - 4.0;
    double Ck[K], Sk[K], R[K], mean = 0.0;
    for (int j = 0; j < N; j++) mean += V[j];
    mean /= N;
    for (int k = 0; k < K; k++) {
        double c = 0.0, s = 0.0, c1 = 0.0, s1 = 0.0, c2 = 0.0, s2 = 0.0;
        for (int j = 0; j < N; j++) {
            c += V[j] * cs[k][j]; s += V[j] * sn[k][j];
            if (j < N / 2) { c1 += V[j] * cs2[k][j]; s1 += V[j] * sn2[k][j]; }
            else { c2 += V[j - N / 2] * cs2[k][j - N / 2]; s2 += V[j - N / 2] * sn2[k][j - N / 2]; }
        }
        Ck[k] = c; Sk[k] = s;
        R[k] = sqrt(c * c + s * s);
        (void)c1; (void)s1; (void)c2; (void)s2;
        /* recompute halves for argmax */
    }
    int kb = 0, k1 = 0, k2 = 0;
    double rmean = 0.0, r1best = -1.0, r2best = -1.0;
    double Rh1[K], Rh2[K];
    for (int k = 0; k < K; k++) {
        if (R[k] > R[kb]) kb = k;
        rmean += R[k];
        double c1 = 0.0, s1 = 0.0, c2 = 0.0, s2 = 0.0;
        for (int j = 0; j < N / 2; j++) {
            c1 += V[j] * cs2[k][j]; s1 += V[j] * sn2[k][j];
            c2 += V[j + N / 2] * cs2[k][j]; s2 += V[j + N / 2] * sn2[k][j];
        }
        Rh1[k] = sqrt(c1 * c1 + s1 * s1); Rh2[k] = sqrt(c2 * c2 + s2 * s2);
        if (Rh1[k] > r1best) { r1best = Rh1[k]; k1 = k; }
        if (Rh2[k] > r2best) { r2best = Rh2[k]; k2 = k; }
    }
    rmean /= K;
    double rss = 0.0, rmax = 0.0;
    for (int j = 0; j < N; j++) {
        double e = V[j] - mean - (2.0 / N) * (Ck[kb] * cs[kb][j] + Sk[kb] * sn[kb][j]);
        rss += e * e;
        if (fabs(e) > rmax) rmax = fabs(e);
    }
    double m1 = 0.0, m2 = 0.0;
    for (int j = 0; j < N / 2; j++) { m1 += V[j]; m2 += V[j + N / 2]; }
    double d1max = 0.0, d2max = 0.0;
    for (int j = 0; j + 1 < N; j++) { double d = fabs(V[j + 1] - V[j]); if (d > d1max) d1max = d; }
    for (int j = 0; j + 2 < N; j++) { double d = fabs(V[j + 2] - 2.0 * V[j + 1] + V[j]); if (d > d2max) d2max = d; }
    f[0] = sqrt(rss / N);
    f[1] = rmax;
    f[2] = m2 / (N / 2) - m1 / (N / 2);
    f[3] = abs(k1 - k2);
    f[4] = R[kb] / rmean;
    f[5] = d1max;
    f[6] = d2max;
    f[7] = kb;
    for (int j = 0; j < NF; j++) f[j] = (f[j] - mu[j]) / sd[j];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, Nn = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, nf, d;
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&d, wb + 8, 4);
    if (magic != MAGIC || nf != NF || d != N ||
        nw != 12 + sizeof(double) * (3L * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 12), *sd = mu + NF,
                 *w = sd + NF, b = w[NF];
    unsigned char *x = Nn ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < Nn; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != N) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, N); return 3; }
        features(xi, mu, sd, f);
        double s = b;
        for (int j = 0; j < NF; j++) s += w[j] * f[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```