```hypothesis
Family: label-anofeat — "anomaly hand-crafted features + ridge logistic (IRLS)". For 64-sample noisy
sinusoid windows, a per-byte additive model (label-linear) cannot express interactions between
neighbouring samples, so spikes, level shifts and frequency changes are hard for it. Instead I
compute 14 per-window features designed for the three anomaly types — max/second-difference and
max first-difference (spikes), a CUSUM of residuals from a least-squares line (level shifts), the
ratio sum(d2^2)/sum(d1^2) plus range of d2 (frequency change), and window mean/std/max-dev — with
squares of the shape features, then fit an L2-regularised logistic model by deterministic full-batch
IRLS (no RNG at all, so byte-identical weights are trivial). Cost is ~a few hundred flops per item,
far below any learned table. Failure evidence: if dev accuracy of this family is <= label-linear
(e.g. the CUSUM/frequency features do not separate the three anomaly types from normal phase
variation), the family does not work and should be dropped.
```

```python
"""label-anofeat: hand-crafted anomaly features + L2 logistic (IRLS) for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (fully deterministic: no RNG)
Features per 64-byte window (x = (b-127.5)/31.875): mean, std, max|d2|, range(d2), max|d1|,
max |CUSUM of least-squares-detrended residuals|, sum(d2^2)/sum(d1^2), max|x-mean|/std, plus
squares of the six shape features (14 total). Ridge IRLS, 25 iterations, lam=0.1 (standardised).
Weights: int32 magic 0x314F4E41, nF; float32 mu[nF], sd[nF], w[nF], b. Decision: score > 0 => class 1."""
import json, struct, sys

import numpy as np

NF = 14
LAM, ITERS = 0.1, 25


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    X = (Xb.astype(np.float64) - 127.5) / 31.875
    n, d = X.shape
    i = np.arange(d, dtype=np.float64)
    im = (d - 1) / 2.0
    iv = ((i - im) ** 2).sum()
    m = X.mean(1)
    s = X.std(1)
    d1 = np.diff(X, axis=1)
    d2 = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]
    f1 = np.abs(d2).max(1)
    f2 = d2.max(1) - d2.min(1)
    f3 = np.abs(d1).max(1)
    b_ = ((X - m[:, None]) * (i - im)).sum(1) / iv
    r = X - m[:, None] - b_[:, None] * (i - im)
    c = np.cumsum(r, axis=1) / np.arange(1, d + 1)
    c -= r.mean(1)[:, None]
    f4 = np.abs(c).max(1)
    f5 = (d2 ** 2).sum(1) / np.maximum((d1 ** 2).sum(1), 1e-12)
    f6 = np.abs(X - m[:, None]).max(1) / np.maximum(s, 1e-12)
    return np.stack([m, s, f1, f2, f3, f4, f5, f6,
                     f1 * f1, f2 * f2, f3 * f3, f4 * f4, f5 * f5, f6 * f6], axis=1)


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(Xb)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-12] = 1.0
    Z = np.hstack([(F - mu) / sd, np.ones((len(F), 1))])
    lamv = np.full(NF + 1, LAM)
    lamv[NF] = 0.0
    w = np.zeros(NF + 1)
    for _ in range(ITERS):
        eta = Z @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -35, 35)))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        Wd = p * (1 - p)
        grad = Z.T @ (p - y) + lamv * w
        H = (Z * Wd[:, None]).T @ Z + np.diag(lamv) + 1e-9 * np.eye(NF + 1)
        step = np.linalg.solve(H, grad)
        nrm = np.abs(step).max()
        if nrm > 5.0:
            step *= 5.0 / nrm
        w -= step
    out = struct.pack("<2i", 0x314F4E41, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:NF].astype("<f4").tobytes() + struct.pack("<f", w[NF])
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat inference: ./infer weights.bin in.rec N
 * Weight format: int32 magic 0x314F4E41, int32 nF; float32 mu[nF], sd[nF], w[nF], b.
 * For each d-byte record compute the 14 features exactly as train.py and emit class 1 iff
 * b + sum_j w[j]*(f[j]-mu[j])/sd[j] > 0, else 0. libc + libm only, C11. */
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

static double *gbuf = NULL;
static long gcap = 0;
static double *getbuf(long n) {
    if (n > gcap) { gbuf = realloc(gbuf, (size_t)n * sizeof(double)); if (!gbuf) { fprintf(stderr, "oom\n"); exit(3); } gcap = n; }
    return gbuf;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x41 || wb[1] != 0x4E || wb[2] != 0x4F || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nF = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (nF != 14 || nw != 8 + 4L * (3 * nF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + nF, *w = sd + nF;
    float bias; memcpy(&bias, w + nF, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long it = 0; it < N; it++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        long d = (long)k;
        if (d < 3) { fprintf(stderr, "record %ld too short\n", it); return 3; }
        double *X = getbuf(4 * d + 4);
        double *r = X + d, *c = X + 2 * d, *d1 = X + 3 * d, *d2 = X + 4 * d - 2;
        double m = 0.0;
        for (long i = 0; i < d; i++) { X[i] = ((double)xi[i] - 127.5) / 31.875; m += X[i]; }
        m /= (double)d;
        double ss = 0.0;
        for (long i = 0; i < d; i++) { double t = X[i] - m; ss += t * t; }
        double s = sqrt(ss / (double)d); if (s < 1e-12) s = 1e-12;
        for (long i = 0; i + 1 < d; i++) d1[i] = X[i + 1] - X[i];
        for (long i = 0; i + 2 < d; i++) d2[i] = X[i + 2] - 2.0 * X[i + 1] + X[i];
        long n1 = d - 1, n2 = d - 2;
        double f1 = fabs(d2[0]), mn2 = d2[0], mx2 = d2[0], f3 = fabs(d1[0]);
        double s2 = 0.0, s1 = 0.0;
        for (long i = 0; i < n2; i++) {
            double a = fabs(d2[i]); if (a > f1) f1 = a;
            if (d2[i] < mn2) mn2 = d2[i]; if (d2[i] > mx2) mx2 = d2[i];
            s2 += d2[i] * d2[i];
        }
        for (long i = 0; i < n1; i++) { double a = fabs(d1[i]); if (a > f3) f3 = a; s1 += d1[i] * d1[i]; }
        double f2 = mx2 - mn2;
        /* least-squares detrend: x_i ~ m + b*(i - im) */
        double im = (double)(d - 1) / 2.0, iv = 0.0, bd = 0.0;
        for (long i = 0; i < d; i++) { double t = (double)i - im; iv += t * t; }
        for (long i = 0; i < d; i++) bd += (X[i] - m) * ((double)i - im);
        bd /= iv;
        double rm = 0.0;
        for (long i = 0; i < d; i++) { r[i] = X[i] - m - bd * ((double)i - im); rm += r[i]; }
        rm /= (double)d;
        double f4 = 0.0, cum = 0.0;
        for (long i = 0; i < d; i++) {
            cum += r[i];
            double ck = cum / (double)(i + 1) - rm;
            double a = fabs(ck); if (a > f4) f4 = a;
        }
        double f5 = s2 / (s1 > 1e-300 ? s1 : 1e-300);
        double f6 = 0.0;
        for (long i = 0; i < d; i++) { double a = fabs(X[i] - m) / s; if (a > f6) f6 = a; }
        double fs[14] = {m, s, f1, f2, f3, f4, f5, f6, f1 * f1, f2 * f2, f3 * f3, f4 * f4, f5 * f5, f6 * f6};
        double score = (double)bias;
        for (int j = 0; j < nF; j++) score += (double)w[j] * (fs[j] - (double)mu[j]) / (double)sd[j];
        unsigned char out = score > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```