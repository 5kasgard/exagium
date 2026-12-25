```hypothesis
Family: label-handfeat — hand-crafted signal features (level, spread, deviation-from-median, first-difference
statistics, zero-crossing rates per half, half-mean shift) + L2 logistic regression trained in Python.
Why: the three injected anomaly types (point spike, +6sd level shift, frequency change) are each directly captured
by a small number of interpretable features (max |x-median|, second-half minus first-half mean, zc2 - zc1), so a
linear model on ~21 features should separate the 10% positives far better than 64 per-byte z-scored tables, which
must learn temporal structure from scratch. Features are computed from raw bytes, so training is fast and fully
deterministic (full-batch gradient descent, no RNG). Inference cost is ~tens of float ops per item, far below
label-linear's 64xW table walk. Failure mode: if anomalies are subtle or my features miss the frequency-change
signature, dev accuracy will fall to the ~90% majority floor; then this family is rejected.
```

```python
"""label-handfeat: hand-crafted 64-sample signal features + L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single process)
weights.bin: int32 magic 0x48465431, F (n features), C (classes, 2), 0; then float32 mu[F], isd[F], w[F], b."""
import json, struct, sys

import numpy as np

MAGIC = 0x48465431
ITERS, LR, L2 = 4000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) - 127.5
    n, d = x.shape
    h = d // 2
    med = np.median(x, axis=1, keepdims=True)
    dev = x - med
    df = np.diff(x, axis=1)
    h1, h2 = x[:, :h], x[:, h:]
    zc = np.sum(x[:, 1:] * x[:, :-1] < 0, axis=1).astype(np.float64)
    zc1 = np.sum(h1[:, 1:] * h1[:, :-1] < 0, axis=1).astype(np.float64)
    zc2 = np.sum(h2[:, 1:] * h2[:, :-1] < 0, axis=1).astype(np.float64)
    sd = x.std(axis=1) + 1e-9
    return np.column_stack([
        x.mean(1), sd, x.min(1), x.max(1), x.max(1) - x.min(1),
        med[:, 0], np.abs(dev).max(1), np.abs(dev).mean(1),
        np.abs(df).mean(1), np.abs(df).max(1), df.std(1) + 1e-9,
        zc, zc1, zc2, zc2 - zc1,
        h1.mean(1), h2.mean(1), h2.mean(1) - h1.mean(1),
        h1.std(1), h2.std(1),
        (np.abs(dev) > 5 * sd[:, None]).sum(1).astype(np.float64),
    ])


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    isd = np.where(sd > 1e-12, 1.0 / np.where(sd > 1e-12, sd, 1.0), 0.0)
    Z = (F - mu) * isd
    n = len(y)
    wp = n / (2.0 * max(y.sum(), 1.0))
    wn = n / (2.0 * max(n - y.sum(), 1.0))
    sw = np.where(y > 0.5, wp, wn)
    w = np.zeros(Z.shape[1])
    b = 0.0
    for _ in range(ITERS):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * sw
        gw = (Z.T @ g) / n + L2 * w
        gb = g.sum() / n
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<4i", MAGIC, Z.shape[1], 2, 0)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-handfeat: ./infer weights.bin in.rec N — computes the same 21 signal features as train.py
 * on each fixed-size byte record, z-scores them, applies the logistic weights, argmax over 2 classes. */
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

static int cmpf(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x48465431) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 21 || C != 2 || nw != 16 + 4L * (3 * F)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4), *isd = mu + F, *w = isd + F;
    float b = w[F];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sig = malloc(sizeof(float) * (N ? 0 : 0) + 16); /* unused placeholder */
    (void)sig;
    float *fbuf = malloc(sizeof(float) * F);
    float *sbuf = NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (int)k, h = d / 2;
        /* signed values */
        double mean = 0, m1 = 0, m2 = 0, s1 = 0, s2 = 0;
        double mn = 1e9, mx = -1e9;
        float *vals = malloc(sizeof(float) * d);
        for (int j = 0; j < d; j++) {
            double v = (double)xi[j] - 127.5;
            vals[j] = (float)v;
            mean += v;
            mn = v < mn ? v : mn; mx = v > mx ? v : mx;
            if (j < h) { m1 += v; s1 += v * v; } else { m2 += v; s2 += v * v; }
        }
        mean /= d; m1 /= h; m2 /= d - h;
        double var = 0;
        for (int j = 0; j < d; j++) { double dv = vals[j] - mean; var += dv * dv; }
        var /= d;
        double sd = var > 0 ? sqrt(var) : 0;
        /* median */
        qsort(vals, d, sizeof(float), cmpf);
        double med = d % 2 ? vals[d / 2] : 0.5 * (vals[d / 2 - 1] + vals[d / 2]);
        double maxdev = 0, sumdev = 0, bigdev = 0;
        for (int j = 0; j < d; j++) {
            double a = vals[j] - med; if (a < 0) a = -a;
            if (a > maxdev) maxdev = a;
            sumdev += a;
            if (a > 5 * (sd + 1e-9)) bigdev += 1;
        }
        double adm = 0, admax = 0, dvar = 0, dsum = 0;
        int zc = 0, zc1 = 0, zc2 = 0;
        for (int j = 0; j + 1 < d; j++) {
            double dfv = vals[j + 1] - vals[j];
            double a = dfv < 0 ? -dfv : dfv;
            dsum += a; if (a > admax) admax = a; dvar += dfv * dfv;
            if (vals[j + 1] * vals[j] < 0) {
                zc++;
                if (j + 1 < h) zc1++; else if (j >= h - 1) zc2++;
            }
        }
        adm = dsum / (d - 1); dvar = dvar / (d - 1);
        double dsd = dvar > 0 ? sqrt(dvar) : 0;
        double fs[21] = {
            mean, sd, mn, mx, mx - mn, med, maxdev, sumdev / d,
            adm, admax, dsd,
            (double)zc, (double)zc1, (double)zc2, (double)(zc2 - zc1),
            m1, m2, m2 - m1,
            sqrt(s1 / h > 0 ? s1 / h : 0) - mean * 0 /* placeholder replaced below */,
            0, bigdev
        };
        /* recompute half stds exactly */
        double v1 = 0, v2 = 0;
        for (int j = 0; j < h; j++) { double dv = vals[j] - m1; v1 += dv * dv; }
        for (int j = h; j < d; j++) { double dv = vals[j] - m2; v2 += dv * dv; }
        fs[18] = sqrt(v1 / h);
        fs[19] = sqrt(v2 / (d - h));
        double z = b;
        for (int j = 0; j < F; j++) z += w[j] * ((float)fs[j] - mu[j]) * isd[j];
        double sc[2] = {0.0, z};
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
        free(vals);
    }
    free(fbuf); free(sbuf);
    return 0;
}
```