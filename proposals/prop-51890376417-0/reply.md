```hypothesis
Family "label-anofit": generative-residual features + linear head. Each 64-sample window is modeled as
mean + single dominant sinusoid (DFT peak over k=1..31, least-squares fit); anomalies then show up as
structure the fit cannot explain: a spike -> huge max |z|-score of the residual, a level shift -> large
half-vs-half mean difference, a frequency change -> strong second spectral peak in the robustly clipped
residual. I compute 7 double-precision features (max z, shift z, 2nd-peak energy/noise, mean|z|, tail
fraction, 2nd-largest |z|, peak energy), standardize them on train, and fit a plain 2-class logistic
regression by deterministic full-batch gradient descent. This should beat the raw-byte table-linear
because the three anomaly types are near-linearly separable in these physically motivated features,
while normal windows concentrate tightly. Cost per item is ~4k flops (7 features), likely cheaper than
the 64x256 table lookups of label-linear. Failure mode: if the generator's noise/spike statistics make
the residual features overlap heavily (e.g. freq-change residual energy comparable to clipped spikes),
dev accuracy will land at or below label-linear's; that result would falsify the family.
```

```python
"""label-anofit: per-window sinusoid fit + residual anomaly features + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (double): 0 max|z| of residual after removing mean + dominant DFT sinusoid (z by MAD sd);
1 |mean(second half)-mean(first half)|/sd; 2 largest DFT peak of the 3.5-sd-clipped residual (k != k*)
divided by 8*sd; 3 mean|z|; 4 fraction |z|>4; 5 second-largest |z|; 6 dominant peak / (8*sd).
Weights: int32 magic 0x414E4631, nfeat, C; then float64 mean[nf], std[nf], W[C][nf], b[C]."""
import json, struct, sys

import numpy as np

MAGIC, NF, C = 0x414E4631, 7, 2
LR, L2R, STEPS = 0.5, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    n = X.shape[0]
    ks = np.arange(1, 32)
    COS = np.cos(2 * np.pi * np.outer(ks, np.arange(64)) / 64)
    SIN = np.sin(2 * np.pi * np.outer(ks, np.arange(64)) / 64)
    Y = X - X.mean(axis=1, keepdims=True)
    M = np.sqrt((Y @ COS.T) ** 2 + (Y @ SIN.T) ** 2)
    best = M.argmax(axis=1)
    F = np.zeros((n, NF))
    for i in range(n):
        y, k = Y[i], best[i]
        c, s = COS[k], SIN[k]
        a = 2.0 / 64 * (y @ c)
        b = 2.0 / 64 * (y @ s)
        r = y - a * c - b * s
        rm = float(np.median(r))
        sd = 1.4826 * float(np.median(np.abs(r - rm)))
        if sd < 1e-9:
            sd = 1e-9
        zs = (r - rm) / sd
        az = np.abs(zs)
        F[i, 0] = az.max()
        F[i, 1] = abs(y[32:].mean() - y[:32].mean()) / sd
        r2 = np.clip(r, -3.5 * sd, 3.5 * sd)
        r2 = r2 - r2.mean()
        M2 = np.sqrt((r2 @ COS.T) ** 2 + (r2 @ SIN.T) ** 2)
        M2[k] = -1.0
        F[i, 2] = M2.max() / (8.0 * sd)
        F[i, 3] = az.mean()
        F[i, 4] = (az > 4.0).mean()
        F[i, 5] = np.sort(az)[-2]
        F[i, 6] = M[i, k] / (8.0 * sd)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    n = F.shape[0]
    mu = F.mean(axis=0)
    sg = F.std(axis=0)
    sg[sg == 0] = 1.0
    Z = (F - mu) / sg
    W = np.zeros((C, NF))
    b = np.zeros(C)
    for _ in range(STEPS):
        logits = Z @ W.T + b
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        P /= n
        gW = P.T @ Z + L2R * W
        gb = P.sum(axis=0)
        W -= LR * gW
        b -= LR * gb
    out = struct.pack("<3i", MAGIC, NF, C)
    out += mu.astype("<f8").tobytes() + sg.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofit: ./infer weights.bin in.rec N
 * Recomputes the 7 residual features per 64-byte record in double, z-scores with stored mean/std,
 * scores with stored logistic weights, writes one 1-byte record (argmax class, first max wins).
 * Weights: int32 magic 0x414E4631, nfeat, C; float64 mean[nf], std[nf], W[C][nf], b[C]. */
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

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median64(const double *v) {
    double s[64];
    memcpy(s, v, sizeof s);
    qsort(s, 64, sizeof(double), cmp_d);
    return 0.5 * (s[31] + s[32]);
}

static double tabC[31][64], tabS[31][64];

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    for (int k = 0; k < 31; k++)
        for (int j = 0; j < 64; j++) {
            double a = 2.0 * M_PI * (k + 1) * j / 64.0;
            tabC[k][j] = cos(a); tabS[k][j] = sin(a);
        }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf, C;
    memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (nf != 7 || C != 2 || nw != 12 + 8L * (2 * nf + (long)C * nf + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 12), *sg = mu + nf;
    const double *W = sg + nf, *b = W + (long)C * nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double y[64], mean = 0.0;
        for (int j = 0; j < 64; j++) mean += xi[j];
        mean /= 64.0;
        for (int j = 0; j < 64; j++) y[j] = (double)xi[j] - mean;
        double bestm = -1.0; int bestk = 0;
        for (int q = 0; q < 31; q++) {
            double c = 0.0, s = 0.0;
            for (int j = 0; j < 64; j++) { c += y[j] * tabC[q][j]; s += y[j] * tabS[q][j]; }
            double m = sqrt(c * c + s * s);
            if (m > bestm) { bestm = m; bestk = q; }
        }
        double a = 0.0, bb = 0.0;
        for (int j = 0; j < 64; j++) { a += y[j] * tabC[bestk][j]; bb += y[j] * tabS[bestk][j]; }
        a = 2.0 / 64.0 * a; bb = 2.0 / 64.0 * bb;
        double r[64], am = 0.0, half1 = 0.0, half2 = 0.0;
        for (int j = 0; j < 64; j++) {
            r[j] = y[j] - a * tabC[bestk][j] - bb * tabS[bestk][j];
            if (j < 32) half1 += y[j]; else half2 += y[j];
        }
        double rm = median64(r);
        double dv[64];
        for (int j = 0; j < 64; j++) dv[j] = fabs(r[j] - rm);
        double sd = 1.4826 * median64(dv);
        if (sd < 1e-9) sd = 1e-9;
        double zs[64], f[7] = {0, 0, 0, 0, 0, 0, 0};
        double mx = 0.0, mx2 = 0.0, sum = 0.0, tail = 0.0;
        for (int j = 0; j < 64; j++) {
            zs[j] = (r[j] - rm) / sd;
            double az = fabs(zs[j]);
            if (az > mx) { mx2 = mx; mx = az; } else if (az > mx2) mx2 = az;
            sum += az;
            if (az > 4.0) tail += 1.0;
        }
        f[0] = mx; f[5] = mx2; f[3] = sum / 64.0; f[4] = tail / 64.0;
        f[1] = fabs(half2 - half1) / 32.0 / sd;
        double r2[64], m2mean = 0.0;
        for (int j = 0; j < 64; j++) {
            double v = r[j];
            if (v > 3.5 * sd) v = 3.5 * sd;
            if (v < -3.5 * sd) v = -3.5 * sd;
            r2[j] = v; m2mean += v;
        }
        m2mean /= 64.0;
        for (int j = 0; j < 64; j++) r2[j] -= m2mean;
        double best2 = -1.0;
        for (int q = 0; q < 31; q++) {
            if (q == bestk) continue;
            double c = 0.0, s = 0.0;
            for (int j = 0; j < 64; j++) { c += r2[j] * tabC[q][j]; s += r2[j] * tabS[q][j]; }
            double m = sqrt(c * c + s * s);
            if (m > best2) best2 = m;
        }
        f[2] = best2 / (8.0 * sd);
        f[6] = bestm / (8.0 * sd);
        double sc[2];
        for (int c = 0; c < C; c++) {
            double v = b[c];
            for (int q = 0; q < nf; q++) v += W[(long)c * nf + q] * ((f[q] - mu[q]) / sg[q]);
            sc[c] = v;
        }
        unsigned char out = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[out]) out = (unsigned char)c;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```