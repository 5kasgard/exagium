```hypothesis
Family: label-anostat — a handcrafted statistical-feature detector with a small logistic head, a new
family (not in the existing list). Anomalies here are spikes, level shifts, and frequency changes on
smooth noisy sinusoids, so features aimed directly at them should separate classes far better than a
linear model on raw bytes: max positive/negative residual vs a centered 9-tap moving average, max
first difference (spike), half-mean difference (level shift), per-half zero-crossing counts and
variance ratio of the residual (frequency change), plus MAD-based tail ratio. Training is just
logistic regression on 12 standardized features — deterministic, seconds to train, and inference is
O(d) double math, cheaper per item than the table dot product. It fails if a linear model on raw
bytes already captures these patterns, i.e. if dev accuracy does not exceed label-linear's.
```

```python
"""label-anostat: handcrafted anomaly-statistics features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (double math, mirrored exactly in infer.c): over v = b/255*8-4, residual R = v - centered
moving average (window 9, clipped edges): max R, max -R, mean|R|, max|diff(v)|, mean(half2)-mean(half1),
zero crossings of R-mean(R) per half, log(var2/var1) of R per half, median|R| (upper median), max|R|/(med+0.1),
mean(v), std(v). Standardized, L2 logistic regression, Adam, minibatches from a seeded permutation.
Weights: int32 magic 0x414E4F31, F; float32 mu[F], sd[F], w[F], b."""
import json, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 0.05, 1e-3, 128, 300
MAGIC = 0x414E4F31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    cs = np.zeros((n, d + 1))
    cs[:, 1:] = np.cumsum(V, axis=1)
    idx = np.arange(d)
    lo, hi = np.clip(idx - 4, 0, d - 1), np.clip(idx + 4, 0, d - 1)
    S = (cs[:, hi + 1] - cs[:, lo]) / (hi - lo + 1)
    R = V - S
    A = np.abs(R)
    f1 = R.max(1)
    f2 = (-R).max(1)
    f3 = A.mean(1)
    dmax = np.abs(np.diff(V, axis=1)).max(1)
    h = d // 2
    level = V[:, h:].mean(1) - V[:, :h].mean(1)
    mr = R.mean(1, keepdims=True)
    cross = (R[:, 1:] - mr) * (R[:, :-1] - mr) < 0
    zc1 = cross[:, :h - 1].sum(1).astype(np.float64)
    zc2 = cross[:, h:d - 1].sum(1).astype(np.float64)
    varh1 = (R[:, :h] ** 2).mean(1)
    varh2 = (R[:, h:] ** 2).mean(1)
    logvr = np.log((varh2 + 1e-9) / (varh1 + 1e-9))
    mad = np.sort(A, axis=1)[:, d // 2]
    ratio = A.max(1) / (mad + 0.1)
    meanv = V.mean(1)
    stdv = V.std(1)
    return np.stack([f1, f2, f3, dmax, level, zc1, zc2, logvr, mad, ratio, meanv, stdv], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    rng = np.random.default_rng(SEED)
    w = np.zeros(Z.shape[1])
    b = 0.0
    m = np.zeros_like(w); v = np.zeros_like(w); mb = 0.0; vb = 0.0
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            p = 1.0 / (1.0 + np.exp(-(z @ w + b)))
            gw = z.T @ (p - yy) / len(yy) + L2 * w
            gb = (p - yy).mean()
            t += 1
            m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, Z.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anostat inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x414E4F31, int32 F; float32 mu[F], sd[F], w[F], b.
 * Feature computation mirrors train.py exactly (double math). Output: one byte, 1 if score > 0. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096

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

static int F;
static float *mu, *sd, *w, *bp;

/* returns w.z + b for the 12 features of one record */
static double score(const unsigned char *bytes, int d) {
    double v[MAXD], cs[MAXD + 1], R[MAXD], A[MAXD];
    if (d < 9 || d % 2 != 0 || d > MAXD) { fprintf(stderr, "bad record length %d\n", d); exit(3); }
    cs[0] = 0.0;
    for (int i = 0; i < d; i++) {
        v[i] = (double)bytes[i] / 255.0 * 8.0 - 4.0;
        cs[i + 1] = cs[i] + v[i];
    }
    for (int i = 0; i < d; i++) {
        int lo = i - 4 < 0 ? 0 : i - 4, hi = i + 4 > d - 1 ? d - 1 : i + 4;
        double S = (cs[hi + 1] - cs[lo]) / (double)(hi - lo + 1);
        R[i] = v[i] - S;
        A[i] = fabs(R[i]);
    }
    double f[12];
    double maxR = R[0], maxNegR = -R[0], sumA = 0.0, maxA = 0.0;
    for (int i = 0; i < d; i++) {
        if (R[i] > maxR) maxR = R[i];
        if (-R[i] > maxNegR) maxNegR = -R[i];
        if (A[i] > maxA) maxA = A[i];
        sumA += A[i];
    }
    f[0] = maxR; f[1] = maxNegR; f[2] = sumA / d;
    double dmax = 0.0;
    for (int i = 1; i < d; i++) { double a = fabs(v[i] - v[i - 1]); if (a > dmax) dmax = a; }
    f[3] = dmax;
    int h = d / 2;
    double s1 = 0, s2 = 0;
    for (int i = 0; i < h; i++) s1 += v[i];
    for (int i = h; i < d; i++) s2 += v[i];
    f[4] = s2 / (d - h) - s1 / h;
    double meanR = 0.0;
    for (int i = 0; i < d; i++) meanR += R[i];
    meanR /= d;
    int zc1 = 0, zc2 = 0;
    for (int i = 0; i + 1 < d; i++) {
        if ((R[i] - meanR) * (R[i + 1] - meanR) < 0.0) {
            if (i < h - 1) zc1++;
            else if (i >= h) zc2++;
        }
    }
    f[5] = (double)zc1; f[6] = (double)zc2;
    double v1 = 0, v2 = 0;
    for (int i = 0; i < h; i++) v1 += R[i] * R[i];
    for (int i = h; i < d; i++) v2 += R[i] * R[i];
    v1 /= h; v2 /= (d - h);
    f[7] = log((v2 + 1e-9) / (v1 + 1e-9));
    double tmp[MAXD];
    for (int i = 0; i < d; i++) tmp[i] = A[i];
    for (int i = 1; i < d; i++) { double key = tmp[i]; int j = i - 1; while (j >= 0 && tmp[j] > key) { tmp[j + 1] = tmp[j]; j--; } tmp[j + 1] = key; }
    double mad = tmp[d / 2];
    f[8] = mad; f[9] = maxA / (mad + 0.1);
    double mv = 0.0;
    for (int i = 0; i < d; i++) mv += v[i];
    mv /= d;
    f[10] = mv;
    double vv = 0.0;
    for (int i = 0; i < d; i++) vv += (v[i] - mv) * (v[i] - mv);
    f[11] = sqrt(vv / d);
    double s = (double)*bp;
    for (int j = 0; j < F; j++) {
        double z = (f[j] - (double)mu[j]) / ((double)sd[j] == 0.0 ? 1.0 : (double)sd[j]);
        s += (double)w[j] * z;
    }
    return s;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char hdr[4] = {(unsigned char)(k & 255), (unsigned char)(k >> 8 & 255),
                            (unsigned char)(k >> 16 & 255), (unsigned char)(k >> 24)};
    fwrite(hdr, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || (wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24) != 0x414E4F31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int)wb[7] << 24;
    if (F < 1 || F > 1024 || nw != 8L + 12L * F + 4L) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *fl = (float *)(wb + 8);
    mu = fl; sd = fl + F; w = fl + 2 * F; bp = fl + 3 * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        out = score(xi, (int)k) > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```