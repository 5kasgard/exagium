```hypothesis
Family: label-harmonic — a structured anomaly detector, not a generic table learner. Each 64-sample window is
de-quantized and fitted with its single dominant sinusoid (DFT, k=1..10). Anomalies then show up directly in
physics-shaped features: max residual / residual rms (spike), mean residual jump between halves (level shift),
energy outside the dominant harmonic (frequency change), split-half spectral difference, and normalized mean/dc
terms. A logistic regression over these ~8 standardized features is trained in numpy (full-batch Adam, fully
deterministic) and exported as weights; infer.c recomputes the DFT features with libm and applies the linear
score. Why it should win: the injected anomalies (±8 sd spike, +6 sd shift, frequency change) are exactly what
these features measure, so separation should be near-perfect while label-linear must learn the same structure
from 64 raw bytes with 4000 examples. Cost: ~700 trig ops per item, far cheaper than a 64-input table dot.
What would show it fails: dev accuracy at or below majority (~0.895) or below label-linear — meaning the windows'
noise/quantization hides the harmonic structure and the feature set is too brittle.
```

```python
"""label-harmonic: dominant-sinusoid fit + residual/shape features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features per 64-byte window (x = b/255*8-4): fit y=x-mean with DFT k=1..10, take best harmonic k*;
f1=max|resid|/rms(resid) (spike); f2=|mean resid 1st half - mean resid 2nd half|/rms (level shift);
f3=energy outside k* / total (frequency change); f4=energy at k* / total; f5=mean/std(y) (dc);
f6=rms(resid)/std(y); f7=total-variation between normalized split-half spectra (k=1..5); f8=k*/10.
Weights file: b"HARM1\0\0" + int32 F + float32 mu[F], sd[F], w[F], b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, ITERS = 1, 0.05, 1e-4, 2000
KS = 10  # harmonics 1..KS


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(B):
    """B: (n,64) uint8 bytes -> (n,8) float64 features."""
    x = B.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = x.shape[0]
    m = x.mean(axis=1)
    y = x - m[:, None]
    F = np.fft.rfft(y, axis=1)
    e = np.zeros((n, KS))
    for k in range(1, KS + 1):
        a = 2.0 * F[:, k].real / 64.0
        b = 2.0 * F[:, k].imag / 64.0
        e[:, k - 1] = a * a + b * b
    Etot = e.sum(axis=1) + 1e-12
    ks = e.argmax(axis=1)
    estar = e[np.arange(n), ks]
    Fk = np.zeros_like(F)
    Fk[np.arange(n), ks + 1] = F[np.arange(n), ks + 1]
    resid = y - np.fft.irfft(Fk, n=64, axis=1)
    r = np.sqrt((resid ** 2).mean(axis=1)) + 1e-9
    sd = y.std(axis=1) + 1e-9
    f1 = np.abs(resid).max(axis=1) / r
    f2 = np.abs(resid[:, :32].mean(axis=1) - resid[:, 32:].mean(axis=1)) / r
    f3 = (Etot - estar) / Etot
    f4 = estar / Etot
    f5 = m / sd
    f6 = r / sd
    h1 = y[:, :32] - y[:, :32].mean(axis=1, keepdims=True)
    h2 = y[:, 32:] - y[:, 32:].mean(axis=1, keepdims=True)
    G1, G2 = np.fft.rfft(h1, axis=1), np.fft.rfft(h2, axis=1)
    e1 = G1[:, 1:6].real ** 2 + G1[:, 1:6].imag ** 2
    e2 = G2[:, 1:6].real ** 2 + G2[:, 1:6].imag ** 2
    p1 = e1 / (e1.sum(axis=1, keepdims=True) + 1e-12)
    p2 = e2 / (e2.sum(axis=1, keepdims=True) + 1e-12)
    f7 = np.abs(p1 - p2).sum(axis=1)
    f8 = (ks + 1) / 10.0
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8], axis=1)


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Z = feats(Xb)
    n, F = Z.shape
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Zs = (Z - mu) / sd
    # logistic regression, full-batch Adam, deterministic
    w = np.zeros(F)
    b = 0.0
    mw = np.zeros(F); vw = np.zeros(F); mb = 0.0; vb = 0.0
    pw = 1.0  # per-class weight (balanced enough; features are strongly separable)
    sw = np.where(y > 0.5, pw, 1.0)
    ssum = sw.sum()
    for t in range(1, ITERS + 1):
        s = Zs @ w + b
        # numerically stable sigmoid
        p = np.where(s >= 0, 1.0 / (1.0 + np.exp(-np.clip(s, -60, 60))),
                     np.exp(np.clip(s, -60, 60)) / (1.0 + np.exp(np.clip(s, -60, 60))))
        g = (p - y) * sw
        gw = (Zs.T @ g) / ssum + L2 * w
        gb = g.sum() / ssum
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = (b"HARM1\x00\x00" + struct.pack("<i", F)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + w.astype("<f4").tobytes() + struct.pack("<f", b))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-harmonic: ./infer weights.bin in.rec N
 * Weights: "HARM1\0\0" + int32 F + float32 mu[F] sd[F] w[F] + float32 b (size = 12 + 16*F bytes).
 * Recomputes the harmonic-fit features in double precision and applies the standardized linear score. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double cs[11][64], sn[11][64];   /* full-window DFT basis, k=1..10 */
static double hc[6][32], hs[6][32];     /* half-window DFT basis, k=1..5 */

static void init_tables(void) {
    for (int k = 1; k <= 10; k++)
        for (int i = 0; i < 64; i++) {
            cs[k][i] = cos(2.0 * M_PI * k * i / 64.0);
            sn[k][i] = sin(2.0 * M_PI * k * i / 64.0);
        }
    for (int k = 1; k <= 5; k++)
        for (int i = 0; i < 32; i++) {
            hc[k][i] = cos(2.0 * M_PI * k * i / 32.0);
            hs[k][i] = sin(2.0 * M_PI * k * i / 32.0);
        }
}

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

static double feats(const unsigned char *rec, double *f) {
    double x[64], y[64], m = 0.0;
    for (int i = 0; i < 64; i++) { x[i] = rec[i] / 255.0 * 8.0 - 4.0; m += x[i]; }
    m /= 64.0;
    double sd = 0.0;
    for (int i = 0; i < 64; i++) { y[i] = x[i] - m; sd += y[i] * y[i]; }
    sd = sqrt(sd / 64.0) + 1e-9;
    double e[11], Etot = 0.0, best = -1.0, bA = 0.0, bB = 0.0; int kstar = 1;
    for (int k = 1; k <= 10; k++) {
        double a = 0.0, b = 0.0;
        for (int i = 0; i < 64; i++) { a += y[i] * cs[k][i]; b += y[i] * sn[k][i]; }
        a *= 2.0 / 64.0; b *= 2.0 / 64.0;
        e[k] = a * a + b * b; Etot += e[k];
        if (e[k] > best) { best = e[k]; kstar = k; bA = a; bB = b; }
    }
    Etot += 1e-12;
    double resid[64], r2 = 0.0, mx = 0.0, h1 = 0.0, h2 = 0.0;
    for (int i = 0; i < 64; i++) {
        resid[i] = y[i] - (bA * cs[kstar][i] + bB * sn[kstar][i]);
        r2 += resid[i] * resid[i];
        if (fabs(resid[i]) > mx) mx = fabs(resid[i]);
        if (i < 32) h1 += resid[i]; else h2 += resid[i];
    }
    double r = sqrt(r2 / 64.0) + 1e-9;
    f[0] = mx / r;
    f[1] = fabs(h1 / 32.0 - h2 / 32.0) / r;
    f[2] = (Etot - e[kstar]) / Etot;
    f[3] = e[kstar] / Etot;
    f[4] = m / sd;
    f[5] = r / sd;
    /* split-half normalized spectra, k=1..5 */
    double mh1 = 0.0, mh2 = 0.0, e1[6] = {0}, e2[6] = {0}, s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < 32; i++) { mh1 += y[i]; mh2 += y[32 + i]; }
    mh1 /= 32.0; mh2 /= 32.0;
    for (int k = 1; k <= 5; k++) {
        double a1 = 0, b1 = 0, a2 = 0, b2 = 0;
        for (int i = 0; i < 32; i++) {
            double u1 = y[i] - mh1, u2 = y[32 + i] - mh2;
            a1 += u1 * hc[k][i]; b1 += u1 * hs[k][i];
            a2 += u2 * hc[k][i]; b2 += u2 * hs[k][i];
        }
        e1[k] = a1 * a1 + b1 * b1; e2[k] = a2 * a2 + b2 * b2;
        s1 += e1[k]; s2 += e2[k];
    }
    s1 += 1e-12; s2 += 1e-12;
    f[6] = 0.0;
    for (int k = 1; k <= 5; k++) f[6] += fabs(e1[k] / s1 - e2[k] / s2);
    f[7] = kstar / 10.0;
    return sd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    init_tables();
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wp = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wp, "HARM1\0\0", 6) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F;
    memcpy(&F, wp + 8, 4);
    if (F != 8 || nw != 12 + 16L * F) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wp + 12), *sd = mu + F, *w = sd + F;
    float bf; memcpy(&bf, w + F, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    double f[8];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feats(xi, f);
        double s = b;
        for (int j = 0; j < F; j++) s += w[j] * (f[j] - mu[j]) / (sd[j] > 0 ? sd[j] : 1.0f);
        out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```