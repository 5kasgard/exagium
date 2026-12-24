```hypothesis
Family: "label-feat-anom" — logistic regression on hand-crafted anomaly features of the dequantized
window, trained with class-weighted full-batch gradient descent; decision threshold tuned on the
card's tuning split (last 20% of train.in) and baked into weights.bin.
Why: label-linear must learn everything from 64 raw byte tables with ~4000 examples, while the three
anomaly types are captured by cheap statistics: spikes by max deviation from a local median,
level shifts by split-half mean/std mismatch, frequency changes by the drop in residual energy after
removing the best single sinusoid in each half (and its difference across halves). Low-dimensional
standardized features let weighted logistic regression handle the 10% imbalance far better, so it
should beat label-linear accuracy; cost stays ~5k flops/item.
Falsification: if dev accuracy is at or below label-linear's (majority floor 0.895), or the tuned
threshold fails to separate classes on the tuning split, the feature set misses the anomaly types.
```
```python
"""Feature-based logistic anomaly detector (label-feat-anom).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features of the 64 dequantized samples: log std; max |z - median| / MAD; max |z - local median5| / MAD;
max |2nd difference| / std; |mean1 - mean2| / std; |log std1 - log std2|; zero-crossing rate per half;
residual-energy fraction after removing the best sinusoid per half (and its cross-half difference).
Class-weighted full-batch logistic GD; threshold tuned on the tuning split (last 20% of train.in),
then the model is refit on all of train. weights.bin: int32 magic 0x46455431, int32 nfeat=11,
float32 threshold(logit), float32 mu[11], scale[11], W[11], b."""
import json, struct, sys

import numpy as np

D, HALF, NFEAT = 64, 32, 11
FGRID = (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)
ITERS, LR, L2 = 4000, 0.3, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def decode(b):
    return (np.frombuffer(b, dtype=np.uint8).astype(np.float64) / 255.0) * 8.0 - 4.0


def half_resid(z, off):
    v = z[off:off + HALF] - z[off:off + HALF].mean()
    E = float(v @ v)
    if E <= 1e-12:
        return 0.0
    best = 0.0
    idx = np.arange(off, off + HALF)
    for f in FGRID:
        ang = 2.0 * np.pi * f * idx / D
        cs, sn = float(v @ np.cos(ang)), float(v @ np.sin(ang))
        best = max(best, (cs * cs + sn * sn) / E)
    return 1.0 - best


def features(X):
    n = X.shape[0]
    F = np.empty((n, NFEAT))
    for r in range(n):
        z = X[r]
        sd = z.std()
        med = np.median(z)
        mad = np.median(np.abs(z - med)) + 1e-6
        lm = np.empty(D)
        for i in range(D):
            lm[i] = np.median(z[max(0, i - 2):min(D, i + 3)])
        d2 = z[2:] - 2.0 * z[1:-1] + z[:-2]
        z1, z2 = z[:HALF], z[HALF:]
        m1, m2 = z1.mean(), z2.mean()
        s1, s2 = z1.std() + 1e-9, z2.std() + 1e-9
        c1, c2 = z1 - m1, z2 - m2
        zcr = lambda v: float(np.sum(v[1:] * v[:-1] < 0)) / (len(v) - 1)
        r1, r2 = half_resid(z, 0), half_resid(z, HALF)
        F[r] = (np.log(sd + 1e-9),
                float(np.max(np.abs(z - med))) / mad,
                float(np.max(np.abs(z - lm))) / mad,
                float(np.max(np.abs(d2))) / (sd + 1e-9),
                abs(m1 - m2) / (sd + 1e-9),
                abs(np.log(s1) - np.log(s2)),
                zcr(c1), zcr(c2), r1, r2, abs(r1 - r2))
    return F


def fit(F, y):
    mu = F.mean(0)
    sc = F.std(0)
    sc[sc < 1e-9] = 1.0
    Z = (F - mu) / sc
    w = np.zeros(Z.shape[1])
    b = 0.0
    wpos = float((y == 0).sum()) / max(1, int((y == 1).sum()))
    sw = np.where(y == 1, wpos, 1.0)
    ssum = sw.sum()
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = sw * (p - y)
        gw = Z.T @ g / ssum + L2 * w
        gb = g.sum() / ssum
        w -= LR * gw
        b -= LR * gb
    return mu, sc, w, b


def logits(F, mu, sc, w, b):
    return ((F - mu) / sc) @ w + b


def main():
    json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = np.stack([decode(r) for r in recs])
    n = len(y)
    nt = n - n // 5  # tuning split: last 20% in file order
    mu, sc, w, b = fit(features(X[:nt]), y[:nt])
    lg = logits(features(X[nt:]), mu, sc, w, b)
    yt = y[nt:]
    thr, best_acc = float(lg.min()) - 1.0, -1.0
    for t in np.concatenate([[thr], np.unique(lg)]):
        acc = float(np.mean((lg > t).astype(np.int64) == yt))
        if acc > best_acc or (acc == best_acc and t > thr):
            best_acc, thr = acc, float(t)
    mu, sc, w, b = fit(features(X), y)  # refit on all of train with tuned threshold
    out = struct.pack("<iif", 0x46455431, NFEAT, thr)
    out += mu.astype("<f4").tobytes() + sc.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-feat-anom inference: ./infer weights.bin in.rec N
 * Recomputes the 11 anomaly features of each 64-byte window and applies the stored
 * standardized logistic model; outputs one byte (0/1) per record.
 * weights.bin: int32 magic 0x46455431, int32 nfeat, float32 thr, float32 mu[nf], sc[nf], W[nf], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define HALF 32
#define NFEAT 11
static const int FGRID[NFEAT] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16};

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static int32_t rd_i32(const unsigned char *p) {
    return (int32_t)((uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24);
}
static float rd_f32(const unsigned char *p) { float v; memcpy(&v, p, 4); return v; }

static int cmpf(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}
static float median(float *a, int n) { /* n <= 5; matches numpy: even n averages middle pair */
    qsort(a, n, sizeof(float), cmpf);
    return (n & 1) ? a[n / 2] : 0.5f * (a[n / 2 - 1] + a[n / 2]);
}

static double half_resid(const float *z, int off) {
    double v[HALF], m = 0.0, E = 0.0, best = 0.0;
    for (int i = 0; i < HALF; i++) { v[i] = z[off + i]; m += v[i]; }
    m /= HALF;
    for (int i = 0; i < HALF; i++) { v[i] -= m; E += v[i] * v[i]; }
    if (E <= 1e-12) return 0.0;
    for (int g = 0; g < NFEAT; g++) {
        double f = FGRID[g];
        double th0 = 2.0 * M_PI * f * off / D, dlt = 2.0 * M_PI * f / D;
        double c = cos(th0), s = sin(th0), cd = cos(dlt), sd = sin(dlt), cs = 0.0, sn = 0.0;
        for (int i = 0; i < HALF; i++) {
            cs += v[i] * c; sn += v[i] * s;
            double nc = c * cd - s * sd;
            s = c * sd + s * cd; c = nc;
        }
        double p = (cs * cs + sn * sn) / E;
        if (p > best) best = p;
    }
    return 1.0 - best;
}

static void features(const unsigned char *rec, float *F) {
    float z[D], lm[D], win[5], d2max = 0.0f;
    double sum = 0.0, sum2 = 0.0;
    for (int i = 0; i < D; i++) {
        z[i] = (float)((double)rec[i] / 255.0 * 8.0 - 4.0);
        sum += z[i]; sum2 += (double)z[i] * z[i];
    }
    double mean = sum / D;
    float sd = (float)sqrt(sum2 / D - mean * mean);
    float tmp[D];
    for (int i = 0; i < D; i++) tmp[i] = z[i];
    float med = median(tmp, D);
    float ad[D];
    for (int i = 0; i < D; i++) ad[i] = fabsf(z[i] - med);
    float mad = median(ad, D) + 1e-6f;
    for (int i = 0; i < D; i++) {
        int a = i - 2 < 0 ? 0 : i - 2, b = i + 3 > D ? D : i + 3, k = 0;
        for (int j = a; j < b; j++) win[k++] = z[j];
        lm[i] = median(win, b - a);
    }
    float dmax = 0.0f, lmax = 0.0f;
    for (int i = 0; i < D; i++) {
        if (fabsf(z[i] - med) > dmax) dmax = fabsf(z[i] - med);
        if (fabsf(z[i] - lm[i]) > lmax) lmax = fabsf(z[i] - lm[i]);
    }
    for (int i = 0; i + 2 < D; i++) {
        float d = fabsf(z[i + 2] - 2.0f * z[i + 1] + z[i]);
        if (d > d2max) d2max = d;
    }
    double m1 = 0.0, m2 = 0.0, s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < HALF; i++) { m1 += z[i]; m2 += z[HALF + i]; }
    m1 /= HALF; m2 /= HALF;
    for (int i = 0; i < HALF; i++) {
        double a = z[i] - m1, b = z[HALF + i] - m2;
        s1 += a * a; s2 += b * b;
    }
    s1 = sqrt(s1 / HALF) + 1e-9; s2 = sqrt(s2 / HALF) + 1e-9;
    int zc1 = 0, zc2 = 0;
    for (int i = 0; i + 1 < HALF; i++) {
        if ((z[i] - m1) * (z[i + 1] - m1) < 0) zc1++;
        if ((z[HALF + i] - m2) * (z[HALF + i + 1] - m2) < 0) zc2++;
    }
    double r1 = half_resid(z, 0), r2 = half_resid(z, HALF);
    F[0] = (float)log((double)sd + 1e-9);
    F[1] = dmax / mad;
    F[2] = lmax / mad;
    F[3] = d2max / (sd + 1e-9f);
    F[4] = (float)fabs(m1 - m2) / (sd + 1e-9f);
    F[5] = (float)fabs(log(s1) - log(s2));
    F[6] = (float)zc1 / (HALF - 1);
    F[7] = (float)zc2 / (HALF - 1);
    F[8] = (float)r1;
    F[9] = (float)r2;
    F[10] = (float)fabs(r1 - r2);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]);
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || rd_i32(wb) != 0x46455431) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = rd_i32(wb + 4);
    if (nf != NFEAT || nw != 12 + 12L * nf) { fprintf(stderr, "bad weights size\n"); return 3; }
    float thr = rd_f32(wb + 8);
    const unsigned char *mu = wb + 12, *sc = mu + 4 * nf, *W = sc + 4 * nf;
    float b = rd_f32(W + 4 * nf);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = (uint32_t)x[pos] | (uint32_t)x[pos + 1] << 8 | (uint32_t)x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        const unsigned char *rec = x + pos + 4;
        pos += 4 + k;
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        float F[NFEAT], logit = b;
        features(rec, F);
        for (int j = 0; j < NFEAT; j++) {
            float s = rd_f32(sc + 4 * j); if (s < 1e-9f) s = 1.0f;
            logit += rd_f32(W + 4 * j) * ((F[j] - rd_f32(mu + 4 * j)) / s);
        }
        unsigned char out = logit > thr ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```