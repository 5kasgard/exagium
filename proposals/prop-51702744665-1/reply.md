```hypothesis
Family: label-anomfeat — handcrafted time-series anomaly features + L2 logistic regression (no existing family does feature engineering on the temporal shape).
Why: the task injects spikes (+-8 sd), level shifts (+6 sd) and frequency changes into smooth sinusoids quantized to bytes. Linear-on-raw-bytes must learn a template over 64 ordinal bytes; instead I decode bytes to samples and compute 10 detectors that directly match the injection modes: max deviation from a 3-point smoother (spike), max |first/second difference|, half-window mean gap and a sliding 8-vs-8 mean shift (level shift), diff-sign changes, diff-energy ratio and high/low half diff-energy gap (frequency change), plus std and range. A convex logistic head on these z-scored features should separate classes with far fewer effective parameters, training in seconds with zero RNG (weights byte-identical by construction).
Falsification: if dev accuracy of the feature model is <= label-linear's dev accuracy (or the max-shift/diff features carry no signal), the hypothesis fails; also fails if C double arithmetic on features diverges from numpy enough to flip predictions (checked implicitly by the dev gate).
```

```python
"""label-anomfeat: handcrafted anomaly features + L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (no RNG, convex full-batch Adam). Weights: int32 magic 0x414E4F31,
int32 nf, float32 mu[nf], sd[nf], w[nf], b. Score = b + w.( (f-mu)/sd ); class 1 if > 0.
Features are computed identically in infer.c (double precision, same op order)."""
import json, struct, sys

import numpy as np

MAGIC = 0x414E4F31
LR, ITERS, L2 = 0.05, 4000, 0.01


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    t = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(t, axis=1)                      # (n,63)
    d2 = np.diff(d1, axis=1)                     # (n,62)
    f1 = np.abs(t[:, 1:-1] - (t[:, :-2] + t[:, 1:-1] + t[:, 2:]) / 3.0).max(axis=1)
    f2 = np.abs(d1).max(axis=1)
    f3 = np.abs(t[:, 32:].mean(axis=1) - t[:, :32].mean(axis=1))
    S = np.zeros((t.shape[0], 65))
    S[:, 1:] = np.cumsum(t, axis=1)
    idx = np.arange(8, 57)
    f4 = (np.abs((S[:, idx + 8] - S[:, idx]) - (S[:, idx] - S[:, idx - 8])) / 8.0).max(axis=1)
    f5 = t.std(axis=1)
    f6 = ((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1).astype(np.float64)
    mu = t.mean(axis=1, keepdims=True)
    f7 = (d1 * d1).sum(axis=1) / (((t - mu) * (t - mu)).sum(axis=1) + 1e-9)
    f8 = np.abs(d2).max(axis=1)
    f9 = t.max(axis=1) - t.min(axis=1)
    f10 = np.abs(np.abs(d1[:, 32:]).mean(axis=1) - np.abs(d1[:, :32]).mean(axis=1))
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    nf = F.shape[1]
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf)
    mb = 0.0; vb = 0.0
    n = len(y)
    for t in range(1, ITERS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(s, -60.0, 60.0)))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<ii", MAGIC, nf)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat: ./infer weights.bin in.rec N
 * weights: int32 magic 0x414E4F31, int32 nf, float32 mu[nf], sd[nf], w[nf], b. */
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

static double feature(const unsigned char *xb, int nf) {
    double t[64], d1[63], d2[62], S[65];
    for (int j = 0; j < 64; j++) t[j] = xb[j] * (8.0 / 255.0) - 4.0;
    for (int j = 0; j < 63; j++) d1[j] = t[j + 1] - t[j];
    for (int j = 0; j < 62; j++) d2[j] = d1[j + 1] - d1[j];
    double f1 = 0.0, f2 = 0.0, f8 = 0.0;
    for (int j = 1; j < 63; j++) {
        double v = fabs(t[j] - (t[j - 1] + t[j] + t[j + 1]) / 3.0);
        if (v > f1) f1 = v;
    }
    for (int j = 0; j < 63; j++) if (fabs(d1[j]) > f2) f2 = fabs(d1[j]);
    for (int j = 0; j < 62; j++) if (fabs(d2[j]) > f8) f8 = fabs(d2[j]);
    double s1 = 0.0, s2 = 0.0;
    for (int j = 0; j < 32; j++) { s1 += t[j]; s2 += t[j + 32]; }
    double f3 = fabs(s2 / 32.0 - s1 / 32.0);
    S[0] = 0.0;
    for (int j = 0; j < 64; j++) S[j + 1] = S[j] + t[j];
    double f4 = 0.0;
    for (int i = 8; i <= 56; i++) {
        double v = fabs((S[i + 8] - S[i]) - (S[i] - S[i - 8])) / 8.0;
        if (v > f4) f4 = v;
    }
    double m = 0.0;
    for (int j = 0; j < 64; j++) m += t[j];
    m /= 64.0;
    double ss = 0.0, f9max = t[0], f9min = t[0];
    for (int j = 0; j < 64; j++) {
        ss += (t[j] - m) * (t[j] - m);
        if (t[j] > f9max) f9max = t[j];
        if (t[j] < f9min) f9min = t[j];
    }
    double f5 = sqrt(ss / 64.0);
    double f6 = 0.0;
    for (int j = 0; j < 62; j++) if (d1[j] * d1[j + 1] < 0.0) f6 += 1.0;
    double dsq = 0.0, ah1 = 0.0, ah2 = 0.0;
    for (int j = 0; j < 63; j++) {
        dsq += d1[j] * d1[j];
        if (j < 32) ah1 += fabs(d1[j]); else ah2 += fabs(d1[j]);
    }
    double f7 = dsq / (ss + 1e-9);
    double f10 = fabs(ah2 / 31.0 - ah1 / 32.0);
    double f9 = f9max - f9min;
    double fv[10] = {f1, f2, f3, f4, f5, f6, f7, f8, f9, f10};
    return fv[nf];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x4F || wb[2] != 0x4E || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf < 1 || nf > 64 || nw != 8L + 12L * nf + 4L) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + nf, *w = sd + nf;
    float bf; memcpy(&bf, wb + 8 + 12L * nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double s = (double)bf;
        for (int j = 0; j < nf; j++) {
            double sdv = (double)sd[j]; if (sdv < 1e-9) sdv = 1.0;
            s += (double)w[j] * ((feature(xi, j) - (double)mu[j]) / sdv);
        }
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```