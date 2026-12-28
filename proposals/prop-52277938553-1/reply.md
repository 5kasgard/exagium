```hypothesis
Family: label-sigfeat — a small hand-crafted signal-feature logistic model for anomaly windows.
Instead of learning from raw bytes, train.py extracts 6 deterministic per-window features that directly
match the three injected anomaly types: max |second difference| and max |z-score| (spikes), the
half-window mean difference (level shifts), the strongest single-frequency DFT amplitude and the
max half-to-half spectrum difference (frequency changes), plus the window sd. A L2-regularised
logistic regression on these standardised features should separate the 10% anomalous windows far
better than a per-byte linear table, because each anomaly type is nearly linearly separable in this
feature space. Full-batch Adam with zero init needs no RNG, so byte-identical retraining is trivial.
Failure mode: if the held-back generator's anomalies differ from these shapes (e.g. drift or multi-point
anomalies), features saturate and dev accuracy would fall to/below the ~0.895 majority floor region or
below label-linear; then this family should be dropped.
```
```python
"""label-sigfeat: hand-crafted signal-feature logistic model for fixed-length anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features per window (bytes z-scored by the window's own mean/sd):
  f1 max |second difference|   (spike)
  f2 max |z|                   (spike)
  f3 mean(y[32:]) - mean(y[:32]) (level shift)
  f4 max |DFT_k| k=1..31       (dominant tone)
  f5 max half-to-half spectrum difference, k=1..15 on 32-point halves (frequency change)
  f6 window sd
L2 logistic regression, full-batch Adam. Weights file: int32 magic 0x31475341, d, nF, 0;
then float32 mu[nF], sd[nF], w[nF], b."""
import json, struct, sys

import numpy as np

LR, STEPS, L2 = 0.1, 4000, 1e-3
MAGIC = 0x31475341


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    Xf = X.astype(np.float64)
    m = Xf.mean(axis=1, keepdims=True)
    s = Xf.std(axis=1, keepdims=True)
    s[s < 1e-12] = 1.0
    Y = (Xf - m) / s
    d2 = np.abs(np.diff(Y, n=2, axis=1)).max(axis=1)
    mx = np.abs(Y).max(axis=1)
    half = Y[:, 32:].mean(axis=1) - Y[:, :32].mean(axis=1)
    ang = 2.0 * np.pi * np.outer(np.arange(1, 32), np.arange(64)) / 64.0
    c, si = np.cos(ang), np.sin(ang)
    f4 = np.hypot(Y @ c.T, Y @ si.T).max(axis=1) / 32.0
    ang2 = 2.0 * np.pi * np.outer(np.arange(1, 16), np.arange(32)) / 32.0
    c2, s2 = np.cos(ang2), np.sin(ang2)
    a1 = np.hypot(Y[:, :32] @ c2.T, Y[:, :32] @ s2.T) / 16.0
    a2 = np.hypot(Y[:, 32:] @ c2.T, Y[:, 32:] @ s2.T) / 16.0
    f5 = np.abs(a2 - a1).max(axis=1)
    return np.stack([d2, mx, half, f4, f5, s[:, 0]], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    n, nf = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, nf, 0)
    out += mu.astype("<f8").astype("<f4").tobytes()
    out += sd.astype("<f8").astype("<f4").tobytes()
    out += w.astype("<f8").astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Features are recomputed per 64-byte window in double precision; score = b + w.z(feat);
 * output record is one byte: score > 0 ? 1 : 0. Weights: int32 magic 0x31475341, d, nF, 0;
 * float32 mu[nF], sd[nF], w[nF], b. */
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

#define D 64
#define NF 6

static void features(const unsigned char *xb, double *f) {
    double m = 0.0;
    for (int t = 0; t < D; t++) m += xb[t];
    m /= D;
    double var = 0.0;
    for (int t = 0; t < D; t++) { double dv = xb[t] - m; var += dv * dv; }
    double s = sqrt(var / D);
    if (s < 1e-12) s = 1e-12;
    double y[D];
    for (int t = 0; t < D; t++) y[t] = (xb[t] - m) / s;
    double d2 = 0.0, mx = 0.0;
    for (int t = 0; t < D; t++) {
        if (fabs(y[t]) > mx) mx = fabs(y[t]);
        if (t >= 2) {
            double v = fabs(y[t] - 2.0 * y[t - 1] + y[t - 2]);
            if (v > d2) d2 = v;
        }
    }
    double m1 = 0.0, m2 = 0.0;
    for (int t = 0; t < 32; t++) { m1 += y[t]; m2 += y[32 + t]; }
    double half = m2 / 32.0 - m1 / 32.0;
    double f4 = 0.0;
    for (int k = 1; k <= 31; k++) {
        double re = 0.0, im = 0.0;
        for (int t = 0; t < D; t++) {
            double a = 2.0 * M_PI * k * t / D;
            re += y[t] * cos(a); im -= y[t] * sin(a);
        }
        double amp = hypot(re, im) / 32.0;
        if (amp > f4) f4 = amp;
    }
    double f5 = 0.0;
    for (int k = 1; k <= 15; k++) {
        double re1 = 0.0, im1 = 0.0, re2 = 0.0, im2 = 0.0;
        for (int t = 0; t < 32; t++) {
            double a = 2.0 * M_PI * k * t / 32.0;
            re1 += y[t] * cos(a);      im1 -= y[t] * sin(a);
            re2 += y[32 + t] * cos(a); im2 -= y[32 + t] * sin(a);
        }
        double dv = fabs(hypot(re2, im2) / 16.0 - hypot(re1, im1) / 16.0);
        if (dv > f5) f5 = dv;
    }
    f[0] = d2; f[1] = mx; f[2] = half; f[3] = f4; f[4] = f5; f[5] = s;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || wb[0] != 0x41 || wb[1] != 0x53 || wb[2] != 0x47 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, nf, zero;
    memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4); memcpy(&zero, wb + 12, 4);
    if (d != D || nf != NF || zero != 0 || nw != 16 + 4L * (3 * NF + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + NF, *w = sd + NF;
    float bf; memcpy(&bf, w + NF, 4);
    double b = bf;
    for (int i = 0; i < NF; i++)
        if (!(sd[i] > 0.0f) || !isfinite(mu[i]) || !isfinite(w[i])) { fprintf(stderr, "bad weights\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double f[NF], score = b;
        features(xi, f);
        for (int j = 0; j < NF; j++) score += w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char out = score > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```