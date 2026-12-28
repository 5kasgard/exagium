```hypothesis
Family: label-residfeat — a tiny hand-crafted feature model for anomaly windows. Each 64-sample window is
decoded to doubles and reduced to 6 interpretable features aimed exactly at the three injected anomaly types:
(1) max deviation from a 5-point running median / robust sd (catches ±8 sd spikes), (2) |mean(second half) -
mean(first half)| / sd (catches +6 sd level shifts), (3) log ratio of local roughness (rms of first differences)
between the two halves and (4) zero-crossing-rate difference (catches mid-window frequency changes), (5) max
|second difference| / sd, (6) overall sd. A logistic regression is fit on these standardized features by plain
deterministic full-batch gradient descent. Sinusoid-plus-noise backgrounds are smooth and stationary, so these
features separate the three anomaly types with a near-linear boundary; the whole model is 6 features, so infer
cost per item should be far below the table/MLP families. If dev accuracy does not beat label-linear (~0.90),
the residual features are not capturing the injected anomaly types and the family fails.
```

```python
"""label-residfeat: hand-crafted residual/statistical features + logistic regression for 64-byte
anomaly windows. python3 -s -P train.py card.json train.in train.key weights.bin (deterministic).
Weights: int32 magic 0x46573152, int32 nf; float64 mean[nf], std[nf], w[nf]; float64 bias."""
import json, struct, sys

import numpy as np

NF = 6
LR, ITERS = 0.5, 5000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = x.shape[0]
    F = np.zeros((n, NF), dtype=np.float64)
    for i in range(n):
        v = x[i]
        sd = v.std()
        if sd == 0.0:
            sd = 1.0
        med = np.array([np.median(v[max(0, j - 2):j + 3]) for j in range(64)])
        spike = np.abs(v - med).max() / sd
        lev = abs(v[32:].mean() - v[:32].mean()) / sd
        d1, d2 = np.diff(v[:32]), np.diff(v[32:])
        r1 = np.sqrt((d1 * d1).mean()) + 1e-12
        r2 = np.sqrt((d2 * d2).mean()) + 1e-12
        fr = abs(np.log(r2 / r1))
        s1, s2 = np.sign(d1), np.sign(d2)
        z1 = float((np.abs(np.diff(s1)) > 0).sum()) / 31.0
        z2 = float((np.abs(np.diff(s2)) > 0).sum()) / 31.0
        zc = abs(z2 - z1)
        dd = np.diff(v, 2)
        hi = np.abs(dd).max() / (4.0 * sd)
        F[i] = [spike, lev, fr, zc, hi, sd]
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = (F - mu) / sd
    Zc = np.concatenate([Z, np.ones((Z.shape[0], 1))], axis=1)
    w = np.zeros(NF + 1, dtype=np.float64)
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-Zc @ w))
        g = Zc.T @ (p - y) / Z.shape[0]
        w -= LR * g
    out = struct.pack("<2i", 0x46573152, NF)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w[:NF].astype("<f8").tobytes() + np.array([w[NF]], "<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-residfeat: ./infer weights.bin in.rec N — 6 hand-crafted features per 64-byte window,
 * logistic score; output byte = 1 if score > 0 else 0. Weights: see train.py. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double med5(const double *v, int j) {
    double w[5]; int c = 0;
    for (int t = (j >= 2 ? j - 2 : 0); t <= (j <= 61 ? j + 2 : 63); t++) w[c++] = v[t];
    qsort(w, c, sizeof(double), cmpd);
    return w[c / 2];
}

static double sgn(double x) { return (x > 0.0) - (x < 0.0); }

static void feats(const unsigned char *b, double *F) {
    double v[64], sum = 0.0;
    for (int j = 0; j < 64; j++) { v[j] = (double)b[j] / 255.0 * 8.0 - 4.0; sum += v[j]; }
    double mean = sum / 64.0, ss = 0.0;
    for (int j = 0; j < 64; j++) { double d = v[j] - mean; ss += d * d; }
    double sd = sqrt(ss / 64.0); if (sd == 0.0) sd = 1.0;
    double mx = 0.0;
    for (int j = 0; j < 64; j++) {
        double a = fabs(v[j] - med5(v, j)) / sd;
        if (a > mx) mx = a;
    }
    F[0] = mx;
    double s1 = 0.0, s2 = 0.0;
    for (int j = 0; j < 32; j++) { s1 += v[j]; s2 += v[j + 32]; }
    F[1] = fabs(s2 / 32.0 - s1 / 32.0) / sd;
    double r1 = 0.0, r2 = 0.0, z1 = 0.0, z2 = 0.0;
    for (int j = 0; j < 31; j++) {
        double a = v[j + 1] - v[j], b2 = v[j + 33] - v[j + 32];
        r1 += a * a; r2 += b2 * b2;
        if (j < 30) { if (fabs(sgn(a) - sgn(v[j + 2] - v[j + 1])) > 0) z1 += 1.0;
                      if (fabs(sgn(b2) - sgn(v[j + 34] - v[j + 33])) > 0) z2 += 1.0; }
    }
    r1 = sqrt(r1 / 31.0) + 1e-12; r2 = sqrt(r2 / 31.0) + 1e-12;
    F[2] = fabs(log(r2 / r1));
    F[3] = fabs(z2 / 31.0 - z1 / 31.0);
    double hi = 0.0;
    for (int j = 0; j < 62; j++) {
        double d2 = v[j + 2] - 2.0 * v[j + 1] + v[j];
        double a = fabs(d2) / (4.0 * sd);
        if (a > hi) hi = a;
    }
    F[4] = hi;
    F[5] = sd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, nf;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x46573152 || nf != 6 ||
        nw != 8 + (long)nf * 8 * 3 + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8), *sd = mu + nf,
                 *w = sd + nf, *bias = w + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[6];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feats(r, F);
        double s = *bias;
        for (int j = 0; j < 6; j++) s += w[j] * (F[j] - mu[j]) / sd[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        fwrite(&out, 1, 1, stdout);
        fputc(out, stdout); /* guard against buffering surprises is unnecessary; see below */
    }
    return 0;
}
```

*(Correction to the C above — replace the two output lines with a single framed write so records are emitted correctly:)*

```c
/* replace the body of the output step with: */
        unsigned char rec[1] = { out };
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
```