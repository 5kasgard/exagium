```hypothesis
Family: label-resid — a hand-built anomaly-signature feature extractor plus a logistic head.
Why: the anomalies are physically structured (spike = one huge outlier, level shift = window mean offset,
frequency change = spectral mass moved to a different DFT bin), so a small fixed feature set should separate
them far better than a linear model over 64 raw z-scored bytes, which must learn the signatures itself.
Features per window (after decoding bytes and robust per-position centering by train median/MAD):
max|z|, |mean z|, RMS z, |second-half minus first-half mean z|, and L1 distance between the window's
normalized 8-bin DFT magnitude and the training mean spectrum. A deterministic full-batch logistic model
on these 5 features is trained; weights fold the standardization in.
Win condition: higher dev accuracy than label-linear (or equal accuracy at much lower per-item cost:
~64*cos/sin + O(64) work, no 64x256 table walk). Failure condition: dev accuracy at or below label-linear,
meaning the injected anomalies are not captured by these signatures.
```

```python
"""label-resid: robust residual + spectral-signature features with a logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Weights: int32 magic 0x52534431, d, K=8, F=5; float32 m[d], s[d], Mnorm[K], w[F], b."""
import json, math, struct, sys

import numpy as np

SEED = 1
D, K, F = 64, 8, 5
LR, ITERS, L2 = 0.5, 4000, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V, m, s, M):
    Z = (V - m) / s
    f0 = np.abs(Z).max(axis=1)
    f1 = np.abs(Z.mean(axis=1))
    f2 = np.sqrt((Z * Z).mean(axis=1))
    f3 = np.abs(Z[:, D // 2:].mean(axis=1) - Z[:, :D // 2].mean(axis=1))
    A = np.exp(-2j * np.pi * np.outer(np.arange(D), np.arange(1, K + 1)) / D)
    mag = np.abs(V @ A)
    mag = mag / mag.sum(axis=1, keepdims=True)
    f4 = np.abs(mag - M).sum(axis=1)
    return np.stack([f0, f1, f2, f3, f4], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == D
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = X * (8.0 / 255.0) - 4.0

    med = np.median(V, axis=0)
    mad = np.median(np.abs(V - med), axis=0)
    s = 1.4826 * mad
    s[s < 1e-3] = 1e-3

    A = np.exp(-2j * np.pi * np.outer(np.arange(D), np.arange(1, K + 1)) / D)
    mag = np.abs(V @ A)
    M = (mag / mag.sum(axis=1, keepdims=True)).mean(axis=0)

    Fs = features(V, med, s, M)
    fmu, fsd = Fs.mean(axis=0), Fs.std(axis=0)
    fsd[fsd < 1e-9] = 1.0
    Zs = (Fs - fmu) / fsd

    w = np.zeros(F)
    b = 0.0
    n = len(y)
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Zs @ w + b)))
        g = (p - y) / n
        gw = Zs.T @ g + L2 * w
        gb = g.sum()
        w -= LR * gw
        b -= LR * gb

    wf = w / fsd
    bf = b - float(np.sum(w * fmu / fsd))

    out = struct.pack("<4i", 0x52534431, D, K, F)
    out += med.astype("<f4").tobytes()
    out += s.astype("<f4").tobytes()
    out += M.astype("<f4").tobytes()
    out += wf.astype("<f4").tobytes()
    out += struct.pack("<f", bf)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N — robust residual + spectral features, logistic head. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    const long expect = 16 + 4L * (64 + 64 + 8 + 5 + 1);
    if (nw != expect || wb[0] != 0x31 || wb[1] != 0x44 || wb[2] != 0x53 || wb[3] != 0x52) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, K, F;
    memcpy(&d, wb + 4, 4); memcpy(&K, wb + 8, 4); memcpy(&F, wb + 12, 4);
    if (d != 64 || K != 8 || F != 5) { fprintf(stderr, "bad weights header\n"); return 3; }
    const float *m = (const float *)(wb + 16);
    const float *s = m + d;
    const float *Mn = s + d;
    const float *w = Mn + K;
    const float *bp = w + F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double v[64], z[64];
        double zmax = 0.0, zsum = 0.0, z2sum = 0.0;
        for (int j = 0; j < d; j++) {
            v[j] = (double)xi[j] * (8.0 / 255.0) - 4.0;
            z[j] = (v[j] - (double)m[j]) / (double)s[j];
            double az = fabs(z[j]);
            if (az > zmax) zmax = az;
            zsum += z[j];
            z2sum += z[j] * z[j];
        }
        double zmean = zsum / d;
        double zrms = sqrt(z2sum / d);
        double hsum = 0.0;
        for (int j = d / 2; j < d; j++) hsum += z[j];
        double fh = fabs(hsum / (d / 2) - zsum / d);
        double mag[8], msum = 0.0;
        for (int kk = 0; kk < K; kk++) {
            double re = 0.0, im = 0.0;
            for (int j = 0; j < d; j++) {
                double a = 2.0 * M_PI * (double)kk * (double)(kk + 1) * 0.0; /* placeholder overwritten below */
                (void)a;
            }
            re = 0.0; im = 0.0;
            for (int j = 0; j < d; j++) {
                double a = 2.0 * M_PI * (double)(kk + 1) * (double)j / 64.0;
                re += v[j] * cos(a);
                im -= v[j] * sin(a);
            }
            mag[kk] = sqrt(re * re + im * im);
            msum += mag[kk];
        }
        if (msum <= 0.0) msum = 1e-30;
        double dist = 0.0;
        for (int kk = 0; kk < K; kk++) dist += fabs(mag[kk] / msum - (double)Mn[kk]);
        double f[5] = {zmax, fabs(zmean), zrms, fh, dist};
        double sc = (double)*bp;
        for (int q = 0; q < F; q++) sc += (double)w[q] * f[q];
        out = sc > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```