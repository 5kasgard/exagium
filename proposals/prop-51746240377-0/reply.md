```hypothesis
Family: label-resid — a deterministic sinusoid-baseline residual detector. Each 64-sample window is
projected onto its DCT-II basis; a smooth reconstruction (lowest 16 coefficients) gives a per-window
baseline, and the classifier works on physical residual/spectral features (max |residual|, residual
energy, high-frequency energy ratios, split-half mean shift, max first difference) rather than raw bytes.
Why: anomalies here are local spikes, level shifts and frequency changes — all of which leak out of a
low-pass sinusoidal baseline — while phase-varying normal sinusoids are absorbed by the baseline. A
linear model in this feature space should separate the classes far better than label-linear's
per-byte tables, which must learn phase-dependent patterns from scratch. Cost: one 64x64 cos table and
O(64^2) per item in C — comparable to or cheaper than the table family's per-byte table walks.
Falsification: if dev accuracy of label-resid does not exceed label-linear (or match it at lower
ns/item), the residual features are not capturing the injected anomaly types and the family fails.
```

```python
"""label-resid: sinusoid-baseline residual features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG at all)
Features (per 64-sample window, float64, identical arithmetic reimplemented in infer.c):
 0 mean, 1 std, 2 max-min, 3 max|resid|, 4 L2(resid) where resid = x - DCT-II recon keeping k<16,
 5 energy frac of DCT coeffs k>=32, 6 energy frac k in [16,32), 7 mean(last32)-mean(first32),
 8 max |first difference|.
Head: L2-regularized logistic regression, full-batch gradient descent, fixed steps.
Weights: int32 magic 0x31534452, int32 NF; float32 mu[NF], sd[NF], w[NF], b."""
import json, struct, sys

import numpy as np

NF = 9
D = 64
MAGIC = 0x31534452
STEPS, LR, L2 = 4000, 0.3, 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_matrix(d):
    k = np.arange(d)[:, None]
    n = (np.arange(d) + 0.5)[None, :]
    return np.cos(np.pi * k * n / d)  # row k = basis k


def feats(X):
    n = X.shape[0]
    Cm = dct_matrix(D)
    c = X @ Cm.T                      # unnormalized DCT-II coefficients
    r = X - c[:, :16] @ Cm[:16, :]    # residual vs smooth baseline
    e = (c ** 2).sum(1) + 1e-12
    dif = np.abs(np.diff(X, axis=1))
    F = np.empty((n, NF), dtype=np.float64)
    F[:, 0] = X.mean(1)
    F[:, 1] = X.std(1)
    F[:, 2] = X.max(1) - X.min(1)
    F[:, 3] = np.abs(r).max(1)
    F[:, 4] = np.sqrt((r ** 2).sum(1))
    F[:, 5] = (c[:, 32:] ** 2).sum(1) / e
    F[:, 6] = (c[:, 16:32] ** 2).sum(1) / e
    F[:, 7] = X[:, 32:].mean(1) - X[:, :32].mean(1)
    F[:, 8] = dif.max(1)
    return F


def main():
    json.load(open(sys.argv[1]))  # card read for contract compliance; features are shape-driven
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0.0] = 1.0
    Z = (F - mu) / sd
    n = Z.shape[0]
    w = np.zeros(NF, dtype=np.float64)
    b = 0.0
    for _ in range(STEPS):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<ii", MAGIC, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes the same residual features as train.py (float64, same formulas), z-scores them with the
 * stored mu/sd and applies the stored logistic head; output byte = logit > 0 ? 1 : 0.
 * Weights: int32 magic 0x31534452, int32 NF; float32 mu[NF], sd[NF], w[NF], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 9
#define MAGIC 0x31534452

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

static void features(const unsigned char *xb, double *F) {
    double x[D], c[D], cm[D];
    for (int i = 0; i < D; i++) x[i] = (double)xb[i];
    for (int k = 0; k < D; k++) {
        double s = 0.0;
        for (int i = 0; i < D; i++) {
            double ang = M_PI * (double)k * ((double)i + 0.5) / (double)D;
            cm[i] = cos(ang);
            s += x[i] * cm[i];
        }
        c[k] = s;
    }
    double e = 1e-12, ehi = 0.0, emid = 0.0;
    for (int k = 0; k < D; k++) {
        e += c[k] * c[k];
        if (k >= 32) ehi += c[k] * c[k];
        else if (k >= 16) emid += c[k] * c[k];
    }
    double rmax = 0.0, r2 = 0.0;
    for (int i = 0; i < D; i++) {
        double rec = 0.0;
        for (int k = 0; k < 16; k++) {
            double ang = M_PI * (double)k * ((double)i + 0.5) / (double)D;
            rec += c[k] * cos(ang);
        }
        double r = x[i] - rec;
        if (fabs(r) > rmax) rmax = fabs(r);
        r2 += r * r;
    }
    double mean = 0.0, m2 = 0.0;
    for (int i = 0; i < D; i++) mean += x[i];
    mean /= (double)D;
    for (int i = 0; i < D; i++) { double dv = x[i] - mean; m2 += dv * dv; }
    double mn = x[0], mx = x[0], h1 = 0.0, h2 = 0.0, dmax = 0.0;
    for (int i = 0; i < 32; i++) h1 += x[i];
    for (int i = 32; i < D; i++) h2 += x[i];
    for (int i = 0; i < D; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    for (int i = 1; i < D; i++) { double dd = fabs(x[i] - x[i - 1]); if (dd > dmax) dmax = dd; }
    F[0] = mean;
    F[1] = sqrt(m2 / (double)D);
    F[2] = mx - mn;
    F[3] = rmax;
    F[4] = sqrt(r2);
    F[5] = ehi / e;
    F[6] = emid / e;
    F[7] = h2 / 32.0 - h1 / 32.0;
    F[8] = dmax;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    long need = 8 + 4L * (3 * NF + 1);
    if (nw < need) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != MAGIC || nf != NF || nw != need) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + NF;
    const float *w = sd + NF;
    float bf; memcpy(&bf, w + NF, 4);
    double b = (double)bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, F);
        double s = b;
        for (int j = 0; j < NF; j++) {
            double d = (double)sd[j];
            if (d == 0.0) d = 1.0;
            s += (double)w[j] * ((F[j] - (double)mu[j]) / d);
        }
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```