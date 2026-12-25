```hypothesis
Family: label-anofeat — a physics-of-the-signal feature detector. Instead of per-byte lookup tables
(label-linear), we hand-code 8 interpretable window features that match the three injected anomaly
types: mean/std/slope, residual std and max |residual| (catches +-8sd spikes), second-difference max
and d2^2/d1^2 energy ratio (catches frequency changes), and half-window mean shift (catches level
shifts). A class-weighted L2 logistic regression (Newton, deterministic, no RNG) is fit on these
features, and infer.c recomputes the same features in C. This should beat label-linear because the
anomalies are simple parametric distortions that 8 scalars capture far more sample-efficiently than
64*2 table weights from 4000 noisy examples; it also infers much cheaper (O(d) scalar math, no
64*W table lookups). If dev accuracy does not exceed label-linear (and cost is not lower), the
feature set is missing what the generator actually injects and the family fails.
```

```python
"""label-anofeat: feature-based anomaly detector for 64-byte ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features (double): mean, std, slope, residual std, max|residual|, max|2nd diff|,
half-window mean shift, d2^2/d1^2 ratio. Class-weighted L2 logistic via Newton.
Weights file: int32 magic 0x314F4E41, int32 F=8; float32 mu[F], sd[F], w[F+1] (last = bias)."""
import json, struct, sys

import numpy as np

F = 8
MAGIC = 0x314F4E41
L2, ITERS = 1e-3, 25
IC = np.arange(64.0) - 31.5
SS = 21776.0  # sum((i-31.5)^2) for i=0..63


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    mean = x.mean(1)
    xc = x - mean[:, None]
    std = np.sqrt((xc * xc).mean(1))
    slope = (xc * IC).sum(1) / SS
    r = xc - slope[:, None] * IC
    rstd = np.sqrt((r * r).mean(1))
    spk = np.abs(r).max(1)
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    spk2 = np.abs(d2).max(1)
    shift = x[:, 32:].mean(1) - x[:, :32].mean(1)
    d1 = np.diff(x, axis=1)
    ratio = (d2 * d2).sum(1) / ((d1 * d1).sum(1) + 1e-9)
    return np.stack([mean, std, slope, rstd, spk, spk2, shift, ratio], axis=1)


def main():
    json.load(open(sys.argv[1]))  # card
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    P = feats(X)
    mu, sd = P.mean(0), P.std(0)
    sd[sd == 0.0] = 1.0
    Z = np.hstack([(P - mu) / sd, np.ones((len(P), 1))])
    w = np.zeros(F + 1)
    l2 = np.full(F + 1, L2)
    l2[F] = 0.0
    cw = np.where(y > 0, (len(y) - y.sum()) / max(y.sum(), 1.0), 1.0)
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -60, 60)))
        g = (Z * (cw * (p - y))[:, None]).mean(0) + l2 * w
        h = (Z * (cw * p * (1 - p))[:, None]).T @ Z / len(y) + np.diag(l2) + 1e-9 * np.eye(F + 1)
        w = w - np.linalg.solve(h, g)
    out = struct.pack("<2i", MAGIC, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the 8 window features in C, standardizes, applies the logistic
 * weight vector, outputs one byte (0/1). Weights: int32 magic 0x314F4E41, int32 F=8,
 * then float32 mu[F], sd[F], w[F+1] (last is bias). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 8
#define MAGIC 0x314F4E41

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

static double fsqrt(double v) { return v > 0.0 ? sqrt(v) : 0.0; }

static void features(const unsigned char *b, double *f) {
    double x[64], r[64], mean = 0.0, vstd = 0.0, slope = 0.0, vrstd = 0.0;
    double spk = 0.0, spk2 = 0.0, d1s = 0.0, d2s = 0.0, m0 = 0.0, m1 = 0.0;
    for (int i = 0; i < 64; i++) { x[i] = (double)b[i] / 255.0 * 8.0 - 4.0; mean += x[i]; }
    mean /= 64.0;
    for (int i = 0; i < 64; i++) {
        double c = x[i] - mean;
        vstd += c * c;
        slope += (i - 31.5) * c; /* equals (i-31.5)*x since sum(ic)=0 */
    }
    slope /= 21776.0;
    vstd = fsqrt(vstd / 64.0);
    for (int i = 0; i < 64; i++) {
        r[i] = x[i] - mean - slope * (i - 31.5);
        vrstd += r[i] * r[i];
        if (i > 0 && i < 63) {
            double d2 = x[i - 1] - 2.0 * x[i] + x[i + 1];
            double a = d2 > 0 ? d2 : -d2;
            if (a > spk2) spk2 = a;
            d2s += d2 * d2;
        }
        if (i < 63) { double d1 = x[i + 1] - x[i]; d1s += d1 * d1; }
        if (i < 32) m0 += x[i]; else m1 += x[i];
    }
    vrstd = fsqrt(vrstd / 64.0);
    for (int i = 0; i < 64; i++) {
        double a = r[i] > 0 ? r[i] : -r[i];
        if (a > spk) spk = a;
    }
    f[0] = mean; f[1] = vstd; f[2] = slope; f[3] = vrstd;
    f[4] = spk; f[5] = spk2; f[6] = m1 / 32.0 - m0 / 32.0;
    f[7] = d2s / (d1s + 1e-9);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != MAGIC || nf != F || nw != 8 + 4L * (3 * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(x + pos + 4, f);
        pos += 4 + k;
        double s = w[F];
        for (int j = 0; j < F; j++) s += w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char best = s > 0.0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```