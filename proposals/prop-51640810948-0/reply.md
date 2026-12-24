```hypothesis
Family: label-structfeat — a structural anomaly-feature detector. Instead of per-byte lookup tables, it extracts a fixed vector of interpretable window statistics that directly match the three injection types in the card: spike (max one-sided curvature residual), level shift (first-half vs second-half mean gap, std change), frequency change (zero-crossing counts per half and their difference), plus roughness (mean/max |first difference|, second differences) and lag-1 autocorrelation of the decoded sinusoid. A class-weighted L2 logistic regression is fit on these standardized features (10% positives, so balancing matters; label-linear's unweighted loss under-weights the rare class). Hypothesis: the injected anomalies are exactly local-structure departures from a smooth noisy sinusoid, so 12 targeted features should separate classes better than 64 z-scored byte tables learned by SGD, and inference is ~12 float ops per item plus a 64-sample pass — far cheaper than 64x2 table lookups. Falsification: if dev accuracy of this family is <= the label-linear baseline (or below majority 0.895), the features miss the injection signature (e.g. quantization destroys the residual signal) and the family should be dropped.
```

```python
"""label-structfeat: structural-feature logistic detector for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features are window statistics targeted at the card's anomaly types (spike / level shift / frequency change);
a class-weighted L2 logistic regression is fit on standardized features with full-batch gradient descent.
Weights format: int32 magic 0x31464153, int32 nf; float32 mu[nf], sd[nf], w[nf], b."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, EPOCHS = 0.5, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    """V: float64 (n, 64) decoded samples. Returns (n, nf) float64 feature matrix."""
    n, d = V.shape
    half = d // 2
    m = V.mean(axis=1)
    sd = V.std(axis=1)
    d1 = np.diff(V, axis=1)
    d2 = V[:, 2:] - 2.0 * V[:, 1:-1] + V[:, :-2]
    resid = V[:, 1:-1] - 0.5 * (V[:, :-2] + V[:, 2:])
    h1, h2 = V[:, :half], V[:, half:]

    def zc(A):
        z = A - A.mean(axis=1, keepdims=True)
        return (z[:, 1:] * z[:, :-1] < 0).sum(axis=1).astype(np.float64)

    z1, z2 = zc(h1), zc(h2)
    l1 = np.zeros(n)
    c = V[:, :-1] - m[:, None]
    v2 = sd * sd
    ok = v2 > 1e-9
    cov = ((V[:, :-1] - m[:, None]) * (V[:, 1:] - m[:, None])).mean(axis=1)
    l1[ok] = cov[ok] / v2[ok]
    F = np.column_stack([
        m, sd,
        np.abs(d1).mean(axis=1), np.abs(d1).max(axis=1),
        np.abs(d2).mean(axis=1), np.abs(d2).max(axis=1),
        np.abs(resid).max(axis=1),
        h1.mean(axis=1) - h2.mean(axis=1),
        h1.std(axis=1) - h2.std(axis=1),
        z1.astype(np.float64), z2.astype(np.float64),
        (z2 - z1).astype(np.float64),
        l1,
    ])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    F = features(V)
    nf = F.shape[1]
    mu = F.mean(axis=0)
    s = F.std(axis=0)
    s[s < 1e-9] = 1.0
    Z = (F - mu) / s

    n1 = float((y == 1).sum()) + 1e-9
    n0 = float((y == 0).sum()) + 1e-9
    w1 = 0.5 * n / n1
    w0 = 0.5 * n / n0
    cw = np.where(y == 1, w1, w0)

    w = np.zeros(nf)
    b = 0.0
    for _ in range(EPOCHS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = cw * (p - y)
        gw = (Z * g[:, None]).sum(axis=0) / n + L2 * w
        gb = g.sum() / n
        w -= LR * gw
        b -= LR * gb

    out = struct.pack("<ii", 0x31464153, nf)
    out += mu.astype("<f4").tobytes() + s.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-structfeat infer: ./infer weights.bin in.rec N
 * Recomputes the structural features per 64-sample window (see train.py), standardizes,
 * thresholds the logistic score. Output: one byte per record (0/1), length-prefixed. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 1024
#define MAXF 64

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x53 || wb[1] != 0x46 || wb[2] != 0x41 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf < 1 || nf > MAXF || nw != (long)(8 + 4 * (3 * nf + 1))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + nf;
    const float *w  = sd + nf;
    float b; memcpy(&b, w + nf, 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double V[MAXD], F[MAXF];

    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos+1] << 8 | x[pos+2] << 16 | (uint32_t)x[pos+3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        int d = (int)k, half = d / 2;
        for (int j = 0; j < d; j++) V[j] = (double)x[pos + 4 + j] * (8.0 / 255.0) - 4.0;
        pos += 4 + k;

        double m = 0, m2 = 0;
        for (int j = 0; j < d; j++) { m += V[j]; m2 += V[j] * V[j]; }
        m /= d; double var = m2 / d - m * m; if (var < 0) var = 0;
        double s = sqrt(var);

        double mad1 = 0, mxd1 = 0, mad2 = 0, mxd2 = 0, mxres = 0;
        for (int j = 0; j + 1 < d; j++) {
            double a = fabs(V[j+1] - V[j]);
            mad1 += a; if (a > mxd1) mxd1 = a;
        }
        mad1 /= (d - 1);
        for (int j = 1; j + 1 < d; j++) {
            double a2 = fabs(V[j+1] - 2.0 * V[j] + V[j-1]);
            mad2 += a2; if (a2 > mxd2) mxd2 = a2;
            double r = fabs(V[j] - 0.5 * (V[j-1] + V[j+1]));
            if (r > mxres) mxres = r;
        }
        mad2 /= (d - 2);

        double h1m = 0, h2m = 0, h1m2 = 0, h2m2 = 0;
        for (int j = 0; j < half; j++) { h1m += V[j]; h1m2 += V[j] * V[j]; }
        for (int j = half; j < d; j++) { h2m += V[j]; h2m2 += V[j] * V[j]; }
        h1m /= half; h2m /= (d - half);
        double h1s = sqrt(h1m2 / half - h1m * h1m); if (h1s < 0) h1s = 0;
        double h2s = sqrt(h2m2 / (d - half) - h2m * h2m); if (h2s < 0) h2s = 0;

        int zc(const double *A, int len, double mean) {
            int c = 0;
            for (int j = 1; j < len; j++)
                if ((A[j] - mean) * (A[j-1] - mean) < 0) c++;
            return c;
        }
        int z1 = zc(V, half, h1m), z2 = zc(V + half, d - half, h2m);

        double cov = 0;
        for (int j = 0; j + 1 < d; j++) cov += (V[j] - m) * (V[j+1] - m);
        cov /= (d - 1);
        double l1 = var > 1e-9 ? cov / var : 0.0;

        int fi = 0;
        F[fi++] = m;                 F[fi++] = s;
        F[fi++] = mad1;              F[fi++] = mxd1;
        F[fi++] = mad2;              F[fi++] = mxd2;
        F[fi++] = mxres;
        F[fi++] = h1m - h2m;         F[fi++] = h1s - h2s;
        F[fi++] = (double)z1;        F[fi++] = (double)z2;
        F[fi++] = (double)(z2 - z1); F[fi++] = l1;
        if (fi != nf) { fprintf(stderr, "feature count mismatch\n"); return 3; }

        double sc = b;
        for (int j = 0; j < nf; j++) sc += (double)w[j] * ((F[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char out = sc > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```