```hypothesis
Family: label-handfeat-glm — a generalized linear model over hand-crafted temporal-anomaly features computed from the 64 decoded samples (mean, std, range, mean/max of first and second differences, second-half-minus-first-half mean shift, normalized lag-1 and lag-2 autocorrelation of the first difference). Rationale: the three injected anomaly types each have a direct signature — a +-8sd spike explodes max|d1|/max|d2|, a +6sd level shift moves the half-window mean difference, and a frequency change alters lag-1/lag-2 autocorrelation — so ~11 interpretable features should separate classes far better than 64 per-byte z-scores as in label-linear, while inference is O(64) scalar ops (cheaper than a 64x256 table lookup plus argmax over 256-entry columns). Training is deterministic class-weighted logistic regression (full-batch Adam, no RNG). Failure mode: if anomalies are only detectable through joint spectral structure beyond these statistics, dev accuracy will fall at or below label-linear (~0.90 majority+noise level); the model should also fail if byte quantization at scale 2 hides the small level shift.
```

```python
"""label-handfeat-glm: hand-crafted temporal-anomaly features + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG, single thread)
Features are computed on decoded samples z = b/255*8 - 4:
  0 mean(z)            1 std(z)            2 mean|d1|          3 max|d1|
  4 mean|d2|           5 max|d2|           6 mean(z[32:])-mean(z[:32])
  7 lag1 autocorr of d1 (normalized)       8 lag2 autocorr of d1 (normalized)
  9 range(z)          10 mean|d1|/max|d1| ratio
Weights format: magic "LHF1", int32 D, then float64 mu[D], sd[D], w[D], b."""
import json, math, struct, sys

import numpy as np

D = 11
STEPS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(z):
    n = z.shape[1]
    d1 = z[:, 1:] - z[:, :-1]
    d2 = z[:, 2:] - 2 * z[:, 1:-1] + z[:, :-2]
    a1 = np.abs(d1).sum(1) / (n - 1)
    m1 = np.abs(d1).max(1)
    a2 = np.abs(d2).sum(1) / (n - 2)
    m2 = np.abs(d2).max(1)
    mu = z.mean(1)
    half = n // 2
    shift = z[:, half:].mean(1) - z[:, :half].mean(1)
    e = (d1 * d1).sum(1) + 1e-30
    lag1 = (d1[:, :-1] * d1[:, 1:]).sum(1) / e
    lag2 = np.zeros(len(z))
    if n >= 4:
        lag2 = (d1[:, :-2] * d1[:, 2:]).sum(1) / e
    rng = z.max(1) - z.min(1)
    ratio = a1 / (m1 + 1e-30)
    return np.stack([mu, z.std(1), a1, m1, a2, m2, shift, lag1, lag2, rng, ratio], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, -1)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    z = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = features(z)
    n, Dn = F.shape
    assert Dn == D
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    S = (F - mu) / sd
    n1 = max(int((y == 1).sum()), 1)
    n0 = max(int((y == 0).sum()), 1)
    sw = np.where(y == 1, n / (2.0 * n1), n / (2.0 * n0))
    w = np.zeros(Dn)
    b = 0.0
    m = np.zeros(Dn)
    v = np.zeros(Dn)
    mb = vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(S @ w + b)))
        r = (p - y) * sw / n
        gw = S.T @ r + L2 * w
        gb = r.sum()
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = b"LHF1" + struct.pack("<i", D)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-handfeat-glm inference: ./infer weights.bin in.rec N
 * Recomputes the 11 temporal features per record in double precision (same
 * definitions as train.py), z-scores with stored mu/sd, and outputs the argmax
 * class byte. Weights: magic "LHF1", int32 D, float64 mu[D], sd[D], w[D], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
#define D 11

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, pos = 0, N = atol(argv[3]);
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 + 4 || memcmp(wb, "LHF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d;
    memcpy(&d, wb + 4, 4);
    if (d < 1 || d > MAXD || nw != 8 + 4 + (long)D * 3 * 8 + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8);
    const double *sd = mu + D;
    const double *w = sd + D;
    double b;
    memcpy(&b, w + D, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int32_t)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        const unsigned char *r = x + pos + 4;
        pos += 4 + k;
        double z[MAXD];
        double sum = 0.0, mx = -1e30, mn = 1e30;
        for (int j = 0; j < d; j++) {
            z[j] = (double)r[j] / 255.0 * 8.0 - 4.0;
            sum += z[j];
            if (z[j] > mx) mx = z[j];
            if (z[j] < mn) mn = z[j];
        }
        double mean = sum / d, var = 0.0;
        for (int j = 0; j < d; j++) var += (z[j] - mean) * (z[j] - mean);
        double std = sqrt(var / d);
        double a1 = 0, m1 = 0, e = 0, lag1 = 0, lag2 = 0, a2 = 0, m2 = 0;
        for (int j = 0; j + 1 < d; j++) {
            double dd = z[j + 1] - z[j];
            a1 += fabs(dd);
            if (fabs(dd) > m1) m1 = fabs(dd);
            e += dd * dd;
            if (j + 2 < d) lag1 += dd * (z[j + 2] - z[j + 1]);
            if (j + 3 < d) lag2 += dd * (z[j + 3] - z[j + 2]);
        }
        a1 /= (d > 1 ? d - 1 : 1);
        for (int j = 0; j + 2 < d; j++) {
            double dd = z[j + 2] - 2.0 * z[j + 1] + z[j];
            a2 += fabs(dd);
            if (fabs(dd) > m2) m2 = fabs(dd);
        }
        a2 /= (d > 2 ? d - 2 : 1);
        lag1 /= (e + 1e-30);
        lag2 /= (e + 1e-30);
        double sh = 0.0;
        {
            double s0 = 0, s1 = 0;
            int half = d / 2;
            for (int j = 0; j < half; j++) s0 += z[j];
            for (int j = half; j < d; j++) s1 += z[j];
            sh = s1 / (d - half) - s0 / half;
        }
        double ratio = a1 / (m1 + 1e-30);
        double f[D] = {mean, std, a1, m1, a2, m2, sh, lag1, lag2, mx - mn, ratio};
        double s = b;
        for (int j = 0; j < D; j++) s += w[j] * ((f[j] - mu[j]) / sd[j]);
        best = s > 0.0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    free(wb); free(x);
    return 0;
}
```