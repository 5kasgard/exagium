```hypothesis
Family: feat-logreg — hand-crafted signal-shape features + balanced L2 logistic regression.
The anomalies are physically structured (a spike = huge |first/second difference|; a level shift = first-half
vs second-half mean gap; a frequency change = shifted discrete-Fourier peak), so ~14 interpretable features
should separate them far better than 64 per-byte linear table rows, which must learn the sinusoid shape from
scratch with only ~4000 examples. Deterministic full-batch Adam (no RNG), class-balanced loss for the 10%
positive rate. Result that would show failure: dev accuracy at or below label-linear's (i.e. no gain over a
per-byte table), meaning the injected anomalies are not captured by these shape statistics.
```
```python
"""feat-logreg: hand-crafted window-shape features + balanced L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features per 64-byte window: mean, std, min, max, range, mean|d1|, max|d1|, max|d2|, std(d1),
half-mean gap, third-mean gap, zero-crossing rate of (x-mean), top-2 DFT magnitude ratio and argmax k (k=1..8).
Weights file: int32 magic 0x464C5231, n_features F; float32 mu[F], sd[F], w[F], b."""
import json, struct, sys
import numpy as np

SEEDLESS = True
F = 14
LR, L2, STEPS = 0.05, 1e-3, 3000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(np.frombuffer(data, np.uint8, k, i + 4))
        i += 4 + k
    return out


def features(X):
    # X: (n,64) uint8 -> float, centred
    x = (X.astype(np.float64) - 127.5) * (8.0 / 255.0)
    n = x.shape[0]
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    mean = x.mean(1)
    std = x.std(1)
    halfgap = x[:, :32].mean(1) - x[:, 32:].mean(1)
    thirdgap = x[:, :21].mean(1) - x[:, 43:].mean(1)
    zc = ((x - mean[:, None])[:, 1:] * (x - mean[:, None])[:, :-1] < 0).mean(1)
    ks = np.arange(1, 9)
    ang = 2 * np.pi * ks[None, :, None] * np.arange(64)[None, None, :] / 64.0
    c = np.cos(ang).transpose(0, 2, 1)  # (8,64)
    s = np.sin(ang).transpose(0, 2, 1)
    xc = x - mean[:, None]
    mag = np.abs(c[None] @ xc[:, None, :].transpose(0, 2, 1)[:, 0] * 0 + (xc[:, None, :] @ c.T)[:, 0, :]) ** 2 \
        + (xc[:, None, :] @ s.T)[:, 0, :] ** 2  # (n,8)
    top = np.argsort(-mag, axis=1)[:, :2]
    m1 = mag[np.arange(n), top[:, 0]]
    m2 = mag[np.arange(n), top[:, 1]]
    ratio = np.log((m1 + 1e-9) / (m2 + 1e-9))
    kbest = (top[:, 0] + 1).astype(np.float64)
    return np.stack([mean, std, x.min(1), x.max(1), x.max(1) - x.min(1),
                     np.abs(d1).mean(1), np.abs(d1).max(1), np.abs(d2).max(1), d1.std(1),
                     halfgap, thirdgap, zc, ratio, kbest], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.stack(records(sys.argv[2]))
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Z = features(X)
    mu, sd = Z.mean(0), Z.std(0)
    sd[sd < 1e-9] = 1.0
    Zs = (Z - mu) / sd
    pos = y.mean()
    wp = 0.5 / max(pos, 1e-6)
    wn = 0.5 / max(1 - pos, 1e-6)
    sw = np.where(y > 0.5, wp, wn)
    n, Fd = Zs.shape
    w = np.zeros(Fd)
    b = 0.0
    m = np.zeros(Fd); v = np.zeros(Fd); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Zs @ w + b)))
        g = (sw[:, None] * (p - y)[:, None]) / sw.sum()
        gw = Zs.T @ g + L2 * w
        gb = g.sum()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", 0x464C5231, Fd)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* feat-logreg: ./infer weights.bin in.rec N
 * Features must match train.py exactly. Weights: int32 magic 0x464C5231, F; float32 mu[F], sd[F], w[F], b.
 * Output record: one byte, 1 if p >= 0.5. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define KMAX 8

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

static double cs[KMAX][D], sn[KMAX][D];

static void init_tables(void) {
    for (int k = 0; k < KMAX; k++)
        for (int i = 0; i < D; i++) {
            double a = 2.0 * M_PI * (k + 1) * i / D;
            cs[k][i] = cos(a); sn[k][i] = sin(a);
        }
}

static void features(const unsigned char *xb, double *z, int F) {
    double x[D], mean = 0, std = 0, mabs1 = 0, max1 = 0, max2 = 0, sd1 = 0;
    for (int i = 0; i < D; i++) { x[i] = ((double)xb[i] - 127.5) * (8.0 / 255.0); mean += x[i]; }
    mean /= D;
    for (int i = 0; i < D; std += (x[i] - mean) * (x[i] - mean), i++);
    std = sqrt(std / D);
    double mn = x[0], mx = x[0];
    for (int i = 0; i < D; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    double m1s = 0, m2s = 0, var1 = 0;
    for (int i = 0; i < D - 1; i++) {
        double d1 = x[i + 1] - x[i];
        mabs1 += fabs(d1); if (fabs(d1) > max1) max1 = fabs(d1);
        var1 += d1 * d1;
        if (i < D - 2) { double d2 = x[i + 2] - 2 * x[i + 1] + x[i]; if (fabs(d2) > max2) max2 = fabs(d2); }
    }
    mabs1 /= D - 1; sd1 = sqrt(var1 / (D - 1));
    double h1 = 0, h2 = 0, t1 = 0, t3 = 0, zc = 0;
    for (int i = 0; i < 32; i++) h1 += x[i];
    for (int i = 32; i < 64; i++) h2 += x[i];
    for (int i = 0; i < 21; i++) t1 += x[i];
    for (int i = 43; i < 64; i++) t3 += x[i];
    for (int i = 1; i < D; i++) if ((x[i] - mean) * (x[i - 1] - mean) < 0) zc += 1.0;
    zc /= D - 1;
    double best1 = -1, best2 = -1; int kb = 0;
    for (int k = 0; k < KMAX; k++) {
        double c = 0, s = 0;
        for (int i = 0; i < D; i++) { double v = x[i] - mean; c += v * cs[k][i]; s += v * sn[k][i]; }
        double m = c * c + s * s;
        if (m > best1) { best2 = best1; best1 = m; kb = k + 1; }
        else if (m > best2) best2 = m;
    }
    double ratio = log((best1 + 1e-9) / (best2 + 1e-9));
    double f[14] = {mean, std, mn, mx, mx - mn, mabs1, max1, max2, sd1,
                    h1 / 32 - h2 / 32, t1 / 21 - t3 / 21, zc, ratio, (double)kb};
    for (int i = 0; i < F && i < 14; i++) z[i] = f[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t F;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&F, wb, 4);
    if (wb[4] != 0x31 || wb[5] != 0x52 || wb[6] != 0x4C || wb[7] != 0x46) { fprintf(stderr, "bad magic\n"); return 3; }
    if (F < 1 || F > 14 || nw != 8 + 4L * (3 * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    float b; memcpy(&b, w + F, 4);
    init_tables();
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double z[14];
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, z, F);
        double s = b;
        for (int j = 0; j < F; j++) {
            double sdj = sd[j] < 1e-9f ? 1.0 : sd[j];
            s += w[j] * ((z[j] - mu[j]) / sdj);
        }
        out1 = (s >= 0.0) ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```