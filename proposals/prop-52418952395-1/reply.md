```hypothesis
Family: label-resfeat — a per-position normal template plus hand-crafted residual features (max/min/mean/std of the residual, peak diff, diff energy, half-window mean shift, extreme values) fed to a small L2 logistic layer.
Why: the anomalies are physically structured (spike => huge max|r| or min r; level shift => |mean r| and half-shift feature; frequency change => diff energy and max|diff|). A 9-feature logistic model captures these nonlinear aggregates that the per-byte linear table cannot express, so it should beat label-linear on dev accuracy while running far cheaper per item (one pass, no per-byte table of 64*256 weights dot products... actually less compute and a tiny weights file).
Check: if dev accuracy of the template+feature logistic is at or below label-linear's (majority floor ~0.895), or the residual features fail to separate the three anomaly types, the family does not help and should be dropped.
```

```python
"""label-resfeat: normal-window template + residual feature logistic for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Idea: decode bytes to values v = x/255*8-4; learn a per-position template of normal windows; compute 9 residual
features per window (max r, min r, mean r, std r, max|diff(v)|, mean diff^2, |late-early residual mean shift|,
max v, min v); standardize; L2 logistic regression with full-batch Adam.
Weights format: int32 magic 0x31465241, int32 d, int32 nF; float32 tpl[d]; float32 mu[nF]; float32 sd[nF];
float32 w[nF+1] (last is bias)."""
import json, struct, sys

import numpy as np

SEED = 1
ITERS, LR, L2 = 4000, 0.05, 1e-3
MAGIC = 0x31465241  # "ARF1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(v, tpl):
    r = v - tpl
    d = np.diff(v, axis=1)
    half = np.abs(r[:, r.shape[1] // 2:].mean(axis=1) - r[:, :r.shape[1] // 2].mean(axis=1))
    return np.stack([
        r.max(axis=1),
        r.min(axis=1),
        r.mean(axis=1),
        r.std(axis=1),
        np.abs(d).max(axis=1),
        (d * d).mean(axis=1),
        half,
        v.max(axis=1),
        v.min(axis=1),
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    norm = v[y == 0] if (y == 0).any() else v
    tpl = norm.mean(axis=0)
    F = features(v, tpl)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n, nf = Z.shape
    Zb = np.concatenate([Z, np.ones((n, 1))], axis=1)
    rng = np.random.default_rng(SEED)
    w = np.zeros(nf + 1)
    m = np.zeros(nf + 1)
    s = np.zeros(nf + 1)
    for t in range(1, ITERS + 1):
        logits = Zb @ w
        p = 1.0 / (1.0 + np.exp(-logits))
        g = Zb.T @ (p - y) / n
        g[:-1] += L2 * w[:-1]
        m = 0.9 * m + 0.1 * g
        s = 0.999 * s + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(s / (1 - 0.999 ** t)) + 1e-12)
    out = struct.pack("<2i", MAGIC, 0)  # placeholder, fixed below
    out = struct.pack("<3i", MAGIC, d, nf)
    out += tpl.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat infer: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x31465241, int32 d, int32 nF; float32 tpl[d], mu[nF], sd[nF], w[nF+1] (bias last).
 * Per record: decode bytes to v = x/255*8-4, compute the 9 residual features in double, standardize,
 * score = w.f + b, output one byte: 1 if score > 0 else 0. */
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
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "ARF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, nf;
    memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4);
    if (d < 2 || nf != 9 || nw != 12L + 4L * ((long)d + 2L * (long)nf + (long)nf + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *tpl = (const float *)(wb + 12);
    const float *mu = tpl + d, *sd = mu + nf, *w = sd + nf;
    double bias = w[nf];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * d);
    double *r = malloc(sizeof(double) * d);
    double *dv = malloc(sizeof(double) * (d - 1));
    if (!v || !r || !dv) { fprintf(stderr, "oom\n"); return 3; }
    unsigned char out[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) v[j] = (double)xi[j] / 255.0 * 8.0 - 4.0;
        for (int j = 0; j < d; j++) r[j] = v[j] - (double)tpl[j];
        for (int j = 0; j + 1 < d; j++) dv[j] = v[j + 1] - v[j];
        double rmax = r[0], rmin = r[0], rsum = 0, rsq = 0;
        for (int j = 0; j < d; j++) {
            if (r[j] > rmax) rmax = r[j];
            if (r[j] < rmin) rmin = r[j];
            rsum += r[j]; rsq += r[j] * r[j];
        }
        double rmean = rsum / d;
        double rvar = rsq / d - rmean * rmean;
        if (rvar < 0) rvar = 0;
        double dmax = 0, dsum = 0;
        for (int j = 0; j + 1 < d; j++) {
            double a = fabs(dv[j]);
            if (a > dmax) dmax = a;
            dsum += dv[j] * dv[j];
        }
        int h = d / 2, late = d - h;
        double lsum = 0, esum = 0;
        for (int j = h; j < d; j++) lsum += r[j];
        for (int j = 0; j < h; j++) esum += r[j];
        double half = fabs(lsum / late - esum / h);
        double vmax = v[0], vmin = v[0];
        for (int j = 1; j < d; j++) {
            if (v[j] > vmax) vmax = v[j];
            if (v[j] < vmin) vmin = v[j];
        }
        double f[9] = {rmax, rmin, rmean, sqrt(rvar), dmax, dsum / (d - 1), half, vmax, vmin};
        double score = bias;
        for (int j = 0; j < nf; j++) {
            double z = (f[j] - (double)mu[j]) / ((double)sd[j] != 0.0 ? (double)sd[j] : 1.0);
            score += (double)w[j] * z;
        }
        out[0] = score > 0.0 ? 1 : 0;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```