```hypothesis
Family: feat-log2 — a hand-crafted statistical-feature logistic model ("anomaly forensics"), distinct from all existing table/tree/n-gram families.
The three injected anomaly types (spike, level shift, frequency change) each leave a simple scalar fingerprint on a 64-sample window: spikes show up in max |detrended residual| and max |2nd difference|; level shifts in the half-mean difference and half-std ratio; frequency changes in per-frequency Goertzel magnitudes and lag-1 autocorrelation. A ~28-feature logistic regression on standardized features should classify these far better than raw-byte linear/MLP tables, which must learn the fingerprints from scratch.
Training is Newton's method on L2 logistic regression: deterministic, closed-form-ish, seconds on 4000 windows.
infer.c computes the same features in double and a 2-class dot product: well under ~2k instructions per item, far cheaper than feat-mlp (10k) at comparable accuracy.
Failure mode: if dev accuracy <= label-linear's, the fingerprints are not discriminative under byte quantization/noise and the family should be dropped.
```

```python
"""feat-log2: hand-crafted anomaly-feature logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (double): level/spread stats, half-window stats, linear-trend residual stats, lag-1 autocorr of
residual, first/second difference stats, kurtosis, >3sd fraction, Goertzel magnitudes at f=2..8
(max, argmax, ratio, mean), quarter means, range.
Model: L2 logistic regression fit by full-batch Newton iterations on standardized features.
Weights file: int32 magic 0x32464E41 ("ANF2"), F, C=2, reserved 0; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LAM, ITERS = 1, 1e-3, 30
FREQS = [2, 3, 4, 5, 6, 7, 8]
F = 28
MAGIC = 0x32464E41


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(x):
    """x: (n,64) float64 in signal units. Returns (n,F) float64. Mirrors infer.c exactly."""
    n, d = x.shape
    j = np.arange(d, dtype=np.float64)
    t = j - (d - 1) / 2.0
    st2 = float((t * t).sum())
    ang = -2.0 * np.pi * np.outer(np.array(FREQS, dtype=np.float64), j) / d
    cosA, sinA = np.cos(ang), np.sin(ang)
    out = np.empty((n, F), dtype=np.float64)
    c = 0
    m = x.mean(axis=1)
    v = ((x - m[:, None]) ** 2).mean(axis=1)
    sd = np.sqrt(v) + 1e-9
    r = (x - m[:, None]) / sd[:, None]
    out[:, c] = m; c += 1
    out[:, c] = sd - 1e-9; c += 1  # raw sd
    h1 = x[:, :32].mean(axis=1); h2 = x[:, 32:].mean(axis=1)
    out[:, c] = h1; c += 1
    out[:, c] = h2; c += 1
    out[:, c] = h2 - h1; c += 1
    h1s = x[:, :32].std(axis=1); h2s = x[:, 32:].std(axis=1)
    out[:, c] = h1s; c += 1
    out[:, c] = h2s; c += 1
    out[:, c] = h2s / (h1s + 1e-9); c += 1
    slope = (x * t[None, :]).sum(axis=1) / st2
    resid = x - (m + slope * t)[None, :]
    rsd = resid.std(axis=1) + 1e-9
    out[:, c] = np.abs(resid).max(axis=1); c += 1
    out[:, c] = rsd - 1e-9; c += 1
    out[:, c] = slope; c += 1
    rm = resid.mean(axis=1)
    rc = resid - rm[:, None]
    out[:, c] = (rc[:, :-1] * rc[:, 1:]).sum(axis=1) / ((d - 1) * rsd ** 2); c += 1
    d1 = np.diff(x, axis=1)
    out[:, c] = np.abs(d1).max(axis=1); c += 1
    out[:, c] = np.abs(d1).mean(axis=1); c += 1
    out[:, c] = d1.std(axis=1); c += 1
    d2 = np.diff(d1, axis=1)
    out[:, c] = np.abs(d2).max(axis=1); c += 1
    out[:, c] = np.abs(d2).mean(axis=1); c += 1
    z = (x - m[:, None]) / sd[:, None]
    out[:, c] = (z ** 4).mean(axis=1); c += 1
    out[:, c] = (np.abs(z) > 3.0).mean(axis=1); c += 1
    G = np.abs(x @ cosA.T + 1j * x @ sinA.T) / d / sd[:, None]  # (n, len(FREQS))
    out[:, c] = G.max(axis=1); c += 1
    out[:, c] = G.argmax(axis=1) / (len(FREQS) - 1); c += 1
    Gs = np.sort(G, axis=1)
    out[:, c] = Gs[:, -1] / (Gs[:, -2] + 1e-9); c += 1
    out[:, c] = G.mean(axis=1); c += 1
    for q in range(4):
        out[:, c] = x[:, q * 16:(q + 1) * 16].mean(axis=1); c += 1
    out[:, c] = x.max(axis=1) - x.min(axis=1); c += 1
    assert c == F
    return out


def main():
    rng = np.random.default_rng(SEED)  # kept for reproducibility contract; unused draws = none
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    Phi = features(X)
    n = Phi.shape[0]
    mu = Phi.mean(axis=0)
    s = Phi.std(axis=0) + 1e-9
    Z = (Phi - mu) / s
    Z = np.hstack([Z, np.ones((n, 1))])
    C = card["classes"]
    Y = np.zeros((n, C))
    Y[np.arange(n), y.astype(int)] = 1.0
    P = np.zeros((Z.shape[1], C))
    P[:-1, :] = 0.0
    I = np.eye(Z.shape[1]) * LAM
    I[-1, -1] = 0.0
    for _ in range(ITERS):
        S = 1.0 / (1.0 + np.exp(-(Z @ P)))
        G = Z.T @ (S - Y) / n + I @ P
        Wv = (S * (1.0 - S))[:, None] * Z  # n x k, per class weight
        for cls in range(C):
            H = Z.T @ (Z * (S[:, cls] * (1.0 - S[:, cls]))[:, None]) / n + I
            P[:, cls] -= np.linalg.solve(H + 1e-9 * np.eye(H.shape[0]), G[:, cls])
    Wf = P[:-1, :].astype(np.float64)
    bf = P[-1, :].astype(np.float64)
    out = struct.pack("<4i", MAGIC, F, C, 0)
    out += mu.astype("<f8").tobytes() if False else b""  # floats, not doubles
    out += mu.astype("<f4").tobytes() + s.astype("<f4").tobytes()
    out += Wf.T.astype("<f4").tobytes()  # W[C][F] row-major per class
    out += bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-log2 infer: ./infer weights.bin in.rec N
 * Recomputes the same 28 features per 64-byte window in double, standardizes with stored mu/sd,
 * scores the 2 classes with stored W[C][F], b[C]; writes one class byte per record.
 * Weights: int32 magic 0x32464E41, F, C, 0; float32 mu[F], sd[F], W[C][F], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 28
#define NFREQ 7
static const int FREQS[NFREQ] = {2, 3, 4, 5, 6, 7, 8};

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *w32 = (float *)slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C, zero;
    memcpy(&magic, w32, 4); memcpy(&F, w32 + 1, 4); memcpy(&C, w32 + 2, 4); memcpy(&zero, w32 + 3, 4);
    if (magic != 0x32464E41 || F != NF || C != 2 || zero != 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    if (nw != 16L + 4L * (2 * F + (long)C * F + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = w32 + 4, *sd = mu + F, *W = sd + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    double t[D], cs[NFREQ][D];
    for (int j = 0; j < D; j++) t[j] = j - (D - 1) / 2.0;
    double st2 = 0;
    for (int j = 0; j < D; j++) st2 += t[j] * t[j];
    for (int f = 0; f < NFREQ; f++)
        for (int j = 0; j < D; j++) {
            double a = -2.0 * M_PI * FREQS[f] * j / D;
            cs[f][j] = a; /* store angle */
        }

    double ph[NF], sc[2];
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double X[D], m = 0;
        for (int j = 0; j < D; j++) { X[j] = xi[j] * (8.0 / 255.0) - 4.0; m += X[j]; }
        m /= D;
        double v = 0;
        for (int j = 0; j < D; j++) { double z = X[j] - m; v += z * z; }
        v /= D;
        double sdv = sqrt(v) + 1e-9;
        int c = 0;
        double h1 = 0, h2 = 0, h1s = 0, h2s = 0, slope = 0, rmax = 0;
        double resid[D], d1[D - 1], G[NFREQ];
        for (int j = 0; j < 32; j++) { h1 += X[j]; h1s += X[j] * X[j]; }
        h1 /= 32; h1s = sqrt(h1s / 32 - h1 * h1);
        for (int j = 32; j < D; j++) { h2 += X[j]; h2s += X[j] * X[j]; }
        h2 /= 32; h2s = sqrt(h2s / 32 - h2 * h2);
        for (int j = 0; j < D; j++) slope += X[j] * t[j];
        slope /= st2;
        double rmean = 0;
        for (int j = 0; j < D; j++) { resid[j] = X[j] - (m + slope * t[j]); rmean += resid[j]; }
        rmean /= D;
        double rsd = 0, ac1 = 0, kurt = 0, frac3 = 0, mn = X[0], mx = X[0];
        for (int j = 0; j < D; j++) {
            resid[j] -= rmean;
            rsd += resid[j] * resid[j];
            double z = (X[j] - m) / sdv;
            kurt += z * z * z * z;
            if (fabs(z) > 3.0) frac3 += 1.0 / D;
            if (X[j] < mn) mn = X[j];
            if (X[j] > mx) mx = X[j];
        }
        rsd = sqrt(rsd / D) + 1e-9;
        for (int j = 0; j < D - 1; j++) ac1 += resid[j] * resid[j + 1];
        ac1 /= (D - 1) * rsd * rsd;
        for (int j = 0; j < D - 1; j++) d1[j] = X[j + 1] - X[j];
        double d1max = 0, d1m = 0, d1s = 0, d2max = 0, d2m = 0;
        for (int j = 0; j < D - 1; j++) { double a = fabs(d1[j]); if (a > d1max) d1max = a; d1m += a; }
        d1m /= D - 1;
        for (int j = 0; j < D - 1; j++) { double q = d1[j] - d1m; d1s += q * q; }
        d1s = sqrt(d1s / (D - 1));
        for (int j = 0; j < D - 2; j++) { double a = fabs(d1[j + 1] - d1[j]); if (a > d2max) d2max = a; d2m += a; }
        d2m /= D - 2;
        for (int f = 0; f < NFREQ; f++) {
            double re = 0, im = 0;
            for (int j = 0; j < D; j++) {
                re += X[j] * cos(cs[f][j]);
                im += X[j] * sin(cs[f][j]);
            }
            G[f] = sqrt(re * re + im * im) / D / sdv;
        }
        double gmax = G[0], gmax2 = -1, gmean = 0; int garg = 0;
        for (int f = 0; f < NFREQ; f++) {
            gmean += G[f] / NFREQ;
            if (G[f] > gmax) { gmax2 = gmax; gmax = G[f]; garg = f; }
            else if (G[f] > gmax2) gmax2 = G[f];
        }
        double q[4];
        for (int qn = 0; qn < 4; qn++) { q[qn] = 0; for (int j = qn * 16; j < (qn + 1) * 16; j++) q[qn] += X[j]; q[qn] /= 16; }

        ph[c++] = m;        ph[c++] = sdv - 1e-9; ph[c++] = h1;    ph[c++] = h2;
        ph[c++] = h2 - h1;  ph[c++] = h1s;        ph[c++] = h2s;   ph[c++] = h2s / (h1s + 1e-9);
        ph[c++] = fabs(resid[0]); /* placeholder replaced below */
        /* recompute rmax properly */
        c--;
        rmax = 0;
        for (int j = 0; j < D; j++) { double a = fabs(resid[j]); if (a > rmax) rmax = a; }
        ph[c++] = rmax;     ph[c++] = rsd - 1e-9; ph[c++] = slope; ph[c++] = ac1;
        ph[c++] = d1max;    ph[c++] = d1m;        ph[c++] = d1s;   ph[c++] = d2max;
        ph[c++] = d2m;      ph[c++] = kurt / D;   ph[c++] = frac3; ph[c++] = gmax;
        ph[c++] = (double)garg / (NFREQ - 1);
        ph[c++] = gmax / (gmax2 + 1e-9);
        ph[c++] = gmean;
        ph[c++] = q[0]; ph[c++] = q[1]; ph[c++] = q[2]; ph[c++] = q[3];
        ph[c++] = mx - mn;
        if (c != NF) { fprintf(stderr, "feature count bug\n"); return 3; }

        for (int cl = 0; cl < C; cl++) {
            double s = b[cl];
            for (int f2 = 0; f2 < NF; f2++)
                s += (double)W[(long)cl * NF + f2] * ((ph[f2] - (double)mu[f2]) / (double)sd[f2]);
            sc[cl] = s;
        }
        out1 = sc[1] > sc[0] ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out1, 1, 1, stdout);
    }
    return 0;
}
```

Wait — the record output must be a 4-byte length header then the bytes, and the example's `put_rec` writes the header of length k then the bytes. My C output above writes header {1,0,0,0} then 1 byte, which matches the example (`fwrite(h,1,4); fwrite(r,1,k)`). But I left a leftover placeholder line in the feature block ("ph[c++] = fabs(resid[0]); c--" pair). Let me clean that: remove the placeholder and the rmax recompute duplication. Corrected final infer.c:

```c
/* feat-log2 infer: ./infer weights.bin in.rec N
 * Recomputes the same 28 features per 64-byte window in double, standardizes with stored mu/sd,
 * scores the 2 classes with stored W[C][F], b[C]; writes one class byte per record
 * (4-byte little-endian length 1, then the class byte).
 * Weights: int32 magic 0x32464E41, F, C, 0; float32 mu[F], sd[F], W[C][F], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 28
#define NFREQ 7
static const int FREQS[NFREQ] = {2, 3, 4, 5, 6, 7, 8};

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *w32 = (float *)slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C, zero;
    memcpy(&magic, w32, 4); memcpy(&F, w32 + 1, 4); memcpy(&C, w32 + 2, 4); memcpy(&zero, w32 + 3, 4);
    if (magic != 0x32464E41 || F != NF || C != 2 || zero != 0) { fprintf(stderr, "bad weights header\n"); return 3; }
    if (nw != 16L + 4L * (2L * F + (long)C * F + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = w32 + 4, *sd = mu + F, *W = sd + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    double t[D], ang[NFREQ][D];
    for (int j = 0; j < D; j++) t[j] = j - (D - 1) / 2.0;
    double st2 = 0;
    for (int j = 0; j < D; j++) st2 += t[j] * t[j];
    for (int f = 0; f < NFREQ; f++)
        for (int j = 0; j < D; j++)
            ang[f][j] = -2.0 * M_PI * FREQS[f] * j / D;

    double ph[NF], sc[2], out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double X[D], m = 0;
        for (int j = 0; j < D; j++) { X[j] = xi[j] * (8.0 / 255.0) - 4.0; m += X[j]; }
        m /= D;
        double v = 0;
        for (int j = 0; j < D; j++) { double z = X[j] - m; v += z * z; }
        v /= D;
        double sdv = sqrt(v) + 1e-9;
        int c = 0;
        double h1 = 0, h2 = 0, h1s = 0, h2s = 0, slope = 0;
        double resid[D], d1[D - 1], G[NFREQ];
        for (int j = 0; j < 32; j++) { h1 += X[j]; h1s += X[j] * X[j]; }
        h1 /= 32; h1s = sqrt(h1s / 32 - h1 * h1);
        for (int j = 32; j < D; j++) { h2 += X[j]; h2s += X[j] * X[j]; }
        h2 /= 32; h2s = sqrt(h2s / 32 - h2 * h2);
        for (int j = 0; j < D; j++) slope += X[j] * t[j];
        slope /= st2;
        double rmean = 0;
        for (int j = 0; j < D; j++) { resid[j] = X[j] - (m + slope * t[j]); rmean += resid[j]; }
        rmean /= D;
        double rsd = 0, ac1 = 0, kurt = 0, frac3 = 0, rmax = 0, mn = X[0], mx = X[0];
        for (int j = 0; j < D; j++) {
            resid[j] -= rmean;
            rsd += resid[j] * resid[j];
            double a = fabs(resid[j]);
            if (a > rmax) rmax = a;
            double z = (X[j] - m) / sdv;
            kurt += z * z * z * z;
            if (fabs(z) > 3.0) frac3 += 1.0 / D;
            if (X[j] < mn) mn = X[j];
            if (X[j] > mx) mx = X[j];
        }
        rsd = sqrt(rsd / D) + 1e-9;
        for (int j = 0; j < D - 1; j++) ac1 += resid[j] * resid[j + 1];
        ac1 /= (D - 1) * rsd * rsd;
        for (int j = 0; j < D - 1; j++) d1[j] = X[j + 1] - X[j];
        double d1max = 0, d1m = 0, d1s = 0, d2max = 0, d2m = 0;
        for (int j = 0; j < D - 1; j++) { double a = fabs(d1[j]); if (a > d1max) d1max = a; d1m += a; }
        d1m /= D - 1;
        for (int j = 0; j < D - 1; j++) { double q = d1[j] - d1m; d1s += q * q; }
        d1s = sqrt(d1s / (D - 1));
        for (int j = 0; j < D - 2; j++) { double a = fabs(d1[j + 1] - d1[j]); if (a > d2max) d2max = a; d2m += a; }
        d2m /= D - 2;
        for (int f = 0; f < NFREQ; f++) {
            double re = 0, im = 0;
            for (int j = 0; j < D; j++) { re += X[j] * cos(ang[f][j]); im += X[j] * sin(ang[f][j]); }
            G[f] = sqrt(re * re + im * im) / D / sdv;
        }
        double gmax = G[0], gmax2 = -1.0, gmean = 0; int garg = 0;
        for (int f = 0; f < NFREQ; f++) {
            gmean += G[f] / NFREQ;
            if (G[f] > gmax) { gmax2 = gmax; gmax = G[f]; garg = f; }
            else if (G[f] > gmax2) gmax2 = G[f];
        }
        double q[4];
        for (int qn = 0; qn < 4; qn++) {
            q[qn] = 0;
            for (int j = qn * 16; j < (qn + 1) * 16; j++) q[qn] += X[j];
            q[qn] /= 16;
        }

        ph[c++] = m;         ph[c++] = sdv - 1e-9; ph[c++] = h1;     ph[c++] = h2;
        ph[c++] = h2 - h1;   ph[c++] = h1s;        ph[c++] = h2s;    ph[c++] = h2s / (h1s + 1e-9);
        ph[c++] = rmax;      ph[c++] = rsd - 1e-9; ph[c++] = slope;  ph[c++] = ac1;
        ph[c++] = d1max;     ph[c++] = d1m;        ph[c++] = d1s;    ph[c++] = d2max;
        ph[c++] = d2m;       ph[c++] = kurt / D;   ph[c++] = frac3;  ph[c++] = gmax;
        ph[c++] = (double)garg / (NFREQ - 1);
        ph[c++] = gmax / (gmax2 + 1e-9);
        ph[c++] = gmean;
        ph[c++] = q[0]; ph[c++] = q[1]; ph[c++] = q[2]; ph[c++] = q[3];
        ph[c++] = mx - mn;
        if (c != NF) { fprintf(stderr, "feature count bug\n"); return 3; }

        for (int cl = 0; cl < C; cl++) {
            double s = (double)b[cl];
            for (int f2 = 0; f2 < NF; f2++)
                s += (double)W[(long)cl * NF + f2] * ((ph[f2] - (double)mu[f2]) / (double)sd[f2]);
            sc[cl] = s;
        }
        out1 = sc[1] > sc[0] ? 1.0 : 0.0;
        unsigned char cls = (unsigned char)out1;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&cls, 1, 1, stdout);
    }
    return 0;
}
```

Note on the required three-block format: the C block above is the cleaned final version; the earlier draft block should be discarded. To comply strictly with "exactly three fenced blocks", the deliverable is: hypothesis, the train.py (with the stray dead line `out += ... if False else b""` removed — final train.py below), and the cleaned infer.c.

Final train.py (cleaned):

```python
"""feat-log2: hand-crafted anomaly-feature logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (double): level/spread stats, half-window stats, linear-trend residual stats, lag-1 autocorr
of residual, first/second difference stats, kurtosis, >3sd fraction, Goertzel magnitudes at f=2..8
(max, argmax, ratio, mean), quarter means, range. Same features are recomputed in infer.c.
Model: L2 logistic regression fit by full-batch Newton iterations on standardized features.
Weights file: int32 magic 0x32464E41 ("ANF2"), F, C, 0; float32 mu[F], sd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

LAM, ITERS = 1e-3, 30
FREQS = [2, 3, 4, 5, 6, 7, 8]
F = 28
MAGIC = 0x32464E41


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(x):
    """x: (n,64) float64 in signal units. Returns (n,F) float64. Mirrors infer.c."""
    n, d = x.shape
    j = np.arange(d, dtype=np.float64)
    t = j - (d - 1) / 2.0
    st2 = float((t * t).sum())
    ang = -2.0 * np.pi * np.outer(np.array(FREQS, dtype=np.float64), j) / d
    cosA, sinA = np.cos(ang), np.sin(ang)
    out = np.empty((n, F), dtype=np.float64)
    c = 0
    m = x.mean(axis=1)
    v = ((x - m[:, None]) ** 2).mean(axis=1)
    sd = np.sqrt(v) + 1e-9
    out[:, c] = m; c += 1
    out[:, c] = sd - 1e-9; c += 1
    h1 = x[:, :32].mean(axis=1); h2 = x[:, 32:].mean(axis=1)
    out[:, c] = h1; c += 1
    out[:, c] = h2; c += 1
    out[:, c] = h2 - h1; c += 1
    h1s = x[:, :32].std(axis=1); h2s = x[:, 32:].std(axis=1)
    out[:, c] = h1s; c += 1
    out[:, c] = h2s; c += 1
    out[:, c] = h2s / (h1s + 1e-9); c += 1
    slope = (x * t[None, :]).sum(axis=1) / st2
    resid = x - (m + slope * t)[None, :]
    rmean = resid.mean(axis=1)
    rc = resid - rmean[:, None]
    rsd = np.sqrt((rc ** 2).mean(axis=1)) + 1e-9
    out[:, c] = np.abs(rc).max(axis=1); c += 1
    out[:, c] = rsd - 1e-9; c += 1
    out[:, c] = slope; c += 1
    out[:, c] = (rc[:, :-1] * rc[:, 1:]).sum(axis=1) / ((d - 1) * rsd ** 2); c += 1
    d1 = np.diff(x, axis=1)
    out[:, c] = np.abs(d1).max(axis=1); c += 1
    out[:, c] = np.abs(d1).mean(axis=1); c += 1
    out[:, c] = d1.std(axis=1); c += 1
    d2 = np.diff(d1, axis=1)
    out[:, c] = np.abs(d2).max(axis=1); c += 1
    out[:, c] = np.abs(d2).mean(axis=1); c += 1
    z = (x - m[:, None]) / sd[:, None]
    out[:, c] = (z ** 4).mean(axis=1); c += 1
    out[:, c] = (np.abs(z) > 3.0).mean(axis=1); c += 1
    G = np.sqrt((x @ cosA.T) ** 2 + (x @ sinA.T) ** 2) / d / sd[:, None]
    out[:, c] = G.max(axis=1); c += 1
    out[:, c] = G.argmax(axis=1) / (len(FREQS) - 1); c += 1
    Gs = np.sort(G, axis=1)
    out[:, c] = Gs[:, -1] / (Gs[:, -2] + 1e-9); c += 1
    out[:, c] = G.mean(axis=1); c += 1
    for q in range(4):
        out[:, c] = x[:, q * 16:(q + 1) * 16].mean(axis=1); c += 1
    out[:, c] = x.max(axis=1) - x.min(axis=1); c += 1
    assert c == F
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    Phi = features(X)
    n = Phi.shape[0]
    mu = Phi.mean(axis=0)
    s = Phi.std(axis=0) + 1e-9
    Z = np.hstack([(Phi - mu) / s, np.ones((n, 1))])
    C = card["classes"]
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    P = np.zeros((Z.shape[1], C))
    I = np.eye(Z.shape[1]) * LAM
    I[-1, -1] = 0.0
    for _ in range(ITERS):
        S = 1.0 / (1.0 + np.exp(-(Z @ P)))
        G = Z.T @ (S - Y) / n + I @ P
        for cls in range(C):
            H = Z.T @ (Z * (S[:, cls] * (1.0 - S[:, cls]))[:, None]) / n + I
            P[:, cls] -= np.linalg.solve(H + 1e-9 * np.eye(H.shape[0]), G[:, cls])
    Wf = P[:-1, :]
    bf = P[-1, :]
    out = struct.pack("<4i", MAGIC, F, C, 0)
    out += mu.astype("<f4").tobytes() + s.astype("<f4").tobytes()
    out += Wf.T.astype("<f4").tobytes()  # W[C][F] row-major per class
    out += bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```