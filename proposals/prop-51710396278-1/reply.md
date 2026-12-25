```hypothesis
Family: label-anofeat — physics-informed feature bank + logistic head. Instead of learning byte tables,
extract the three anomaly mechanisms the card names as interpretable features of each 64-sample window:
robust z-score of extreme points (spike), maximum split-point mean shift (level shift), and DFT energy
at k=1..6 plus residual after removing the two dominant sinusoids (frequency change), plus median/std,
first/second differences, residual RMS/max. Train a deterministic class-weighted logistic regression on
~15 standardized features in numpy; infer.c recomputes the same features in plain C and takes the argmax.
Why: the anomalies are generative and linearly separable in this feature space (a spike gives huge z/diff,
a shift gives a large split mean gap, a frequency change moves energy to higher harmonics and residual),
so it should beat byte-level logistic regression (label-linear) clearly; majority floor is 0.895.
Falsification: if dev accuracy <= label-linear's or per-item cost is worse, the feature bank misses the
generators; check per-type dev errors to see which feature failed.
```

```python
"""label-anofeat: interpretable anomaly feature bank + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, full-batch Adam)
Features (float64, fixed count): median, std, max robust |z|/30, max |dx|/8, max |d2x|/16,
max split-mean |gap|/8 (s=8..56), DFT magnitudes k=1..6 /32, ratio sum(m2..m6)/m1,
residual RMS and max |res| after removing sinusoids k=1,2. Standardized by train mu/sd, clipped +/-10.
Weights file: int32 magic 0x314F4E41, F, C; float32 mu[F], sd[F], W[F*C] row-major, b[C]."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x314F4E41
SEED, LR, L2, EPOCHS, WPOS_CAP = 1, 0.05, 1e-4, 300, 5.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    med = np.median(x, axis=1, keepdims=True)
    mad = np.maximum(np.median(np.abs(x - med), axis=1, keepdims=True), 1e-9)
    z = np.clip((x - med) / mad, -30, 30)
    zmax = np.abs(z).max(1) / 30.0
    dx = np.abs(np.diff(x, axis=1)).max(1) / 8.0
    d2 = np.abs(np.diff(x, 2, axis=1)).max(1) / 16.0
    pre = np.cumsum(x, axis=1)
    tot = pre[:, -1]
    s = np.arange(8, 57)
    left = pre[:, s - 1]
    shift = np.abs(left / s - (tot[:, None] - left) / (64 - s)).max(1) / 8.0
    i = np.arange(64)
    M = []
    for k in range(1, 7):
        ang = 2.0 * math.pi * k * i / 64.0
        a, b = x @ np.cos(ang), x @ np.sin(ang)
        M.append(np.sqrt(a * a + b * b) / 32.0)
    M = np.stack(M, 1)
    r6 = M[:, 1:].sum(1) / (M[:, 0] + 1e-9)
    ang1, ang2 = 2.0 * math.pi * i / 64.0, 2.0 * math.pi * 2.0 * i / 64.0
    a1, b1 = x @ np.cos(ang1), x @ np.sin(ang1)
    a2, b2 = x @ np.cos(ang2), x @ np.sin(ang2)
    xh = (2.0 / 64.0) * (np.outer(a1, np.cos(ang1)) + np.outer(b1, np.sin(ang1))
                         + np.outer(a2, np.cos(ang2)) + np.outer(b2, np.sin(ang2))) + med
    res = x - xh
    rrms = np.sqrt((res * res).mean(1))
    rmax = np.abs(res).max(1)
    return np.column_stack([med[:, 0], x.std(1), zmax, dx, d2, shift, M, r6, rrms, rmax])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)  # fixed seed; nothing random is actually consumed
    Fm = feats(X)
    F = Fm.shape[1]
    mu, sd = Fm.mean(0), np.maximum(Fm.std(0), 1e-6)
    Z = np.clip((Fm - mu) / sd, -10, 10)
    n = len(y)
    npos = int((y == 1).sum())
    wp = min(WPOS_CAP, (n - npos) / max(npos, 1)) if C == 2 else 1.0
    sw = np.where(y == 1, wp, 1.0).astype(np.float64)
    W = np.zeros((F, C)); b = np.zeros(C)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    idx = np.arange(n)
    for t in range(1, EPOCHS + 1):
        logits = Z @ W + b
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits); p /= p.sum(1, keepdims=True)
        p[idx, y] -= 1.0
        g = p * sw[:, None] / n
        gW = Z.T @ g + L2 * W
        gb = g.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = (struct.pack("<3i", MAGIC, F, C)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + W.astype("<f4").tobytes() + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)
    _ = rng  # determinism guaranteed without RNG use


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the anomaly feature bank per 64-byte record (see train.py), standardizes with stored
 * mu/sd, clips to +/-10, and outputs the argmax class byte. Weights: int32 magic 0x314F4E41, F, C;
 * float32 mu[F], sd[F], W[F*C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGICK 0x314F4E41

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

static void isort64(double *a) {
    for (int i = 1; i < 64; i++) {
        double v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

static double med64(double *a) { isort64(a); return (a[31] + a[32]) / 2.0; }

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void features(const unsigned char *rec, double *f) {
    double x[64], tmp[64], pre[65];
    for (int j = 0; j < 64; j++) x[j] = (double)rec[j] * (8.0 / 255.0) - 4.0;
    memcpy(tmp, x, sizeof tmp);
    double med = med64(tmp);
    for (int j = 0; j < 64; j++) tmp[j] = fabs(x[j] - med);
    double mad = med64(tmp);
    if (mad < 1e-9) mad = 1e-9;
    double zmax = 0.0;
    for (int j = 0; j < 64; j++) {
        double z = fabs(x[j] - med) / mad;
        if (z > 30.0) z = 30.0;
        if (z > zmax) zmax = z;
    }
    f[2] = zmax / 30.0;
    pre[0] = 0.0;
    for (int j = 0; j < 64; j++) pre[j + 1] = pre[j] + x[j];
    double mean = pre[64] / 64.0, var = 0.0;
    for (int j = 0; j < 64; j++) { double d = x[j] - mean; var += d * d; }
    f[0] = med;
    f[1] = sqrt(var / 64.0);
    double dx = 0.0, d2 = 0.0;
    for (int j = 0; j + 1 < 64; j++) { double v = fabs(x[j + 1] - x[j]); if (v > dx) dx = v; }
    for (int j = 0; j + 2 < 64; j++) { double v = fabs(x[j + 2] - 2.0 * x[j + 1] + x[j]); if (v > d2) d2 = v; }
    f[3] = dx / 8.0;
    f[4] = d2 / 16.0;
    double shift = 0.0;
    for (int s = 8; s <= 56; s++) {
        double l = pre[s];
        double v = fabs(l / s - (pre[64] - l) / (64 - s));
        if (v > shift) shift = v;
    }
    f[5] = shift / 8.0;
    double M[6];
    for (int k = 1; k <= 6; k++) {
        double a = 0.0, b = 0.0;
        for (int j = 0; j < 64; j++) {
            double ang = 2.0 * M_PI * k * j / 64.0;
            a += x[j] * cos(ang); b += x[j] * sin(ang);
        }
        M[k - 1] = sqrt(a * a + b * b) / 32.0;
        f[5 + k] = M[k - 1];
    }
    double hi = 0.0;
    for (int k = 1; k < 6; k++) hi += M[k];
    f[12] = hi / (M[0] + 1e-9);
    double a1 = 0.0, b1 = 0.0, a2 = 0.0, b2 = 0.0;
    for (int j = 0; j < 64; j++) {
        double g1 = 2.0 * M_PI * j / 64.0, g2 = 2.0 * g1;
        a1 += x[j] * cos(g1); b1 += x[j] * sin(g1);
        a2 += x[j] * cos(g2); b2 += x[j] * sin(g2);
    }
    double ss = 0.0, rmax = 0.0;
    for (int j = 0; j < 64; j++) {
        double g1 = 2.0 * M_PI * j / 64.0, g2 = 2.0 * g1;
        double xh = (2.0 / 64.0) * (a1 * cos(g1) + b1 * sin(g1) + a2 * cos(g2) + b2 * sin(g2)) + med;
        double r = x[j] - xh;
        ss += r * r;
        if (fabs(r) > rmax) rmax = fabs(r);
    }
    f[13] = sqrt(ss / 64.0);
    f[14] = rmax;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int F, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != MAGICK || F < 1 || F > 4096 || C < 1 || C > 256 ||
        nw != 12 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[64], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(r, f);
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int j = 0; j < F; j++) {
            double v = (f[j] - (double)mu[j]) / (double)sd[j];
            if (v > 10.0) v = 10.0;
            if (v < -10.0) v = -10.0;
            for (int c = 0; c < C; c++) sc[c] += v * (double)W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```