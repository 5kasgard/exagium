```hypothesis
Family: label-statfeat — hand-crafted robust time-series statistics per 64-sample window (mean, std, median, MAD-scaled noise, max deviation from median, half-window mean shift, mean/max first difference, per-half zero-crossing rates and their gap), standardized and fed to a multinomial logistic head.

Why it should do well: the three injected anomaly types map directly onto single features — a ±8sd spike hits max-deviation and max-difference, a +6sd level shift hits the half-window mean difference, and a frequency change hits the zero-crossing gap. A linear model on these ~11 scale-free features should separate the 10% positives far better than 64 per-byte z-scored lookup tables (label-linear), which must learn temporal structure from scratch. It is also ~50x cheaper per item at inference (O(d) arithmetic, no 64x256 table walk).

What would show it fails: dev accuracy at or below label-linear, or the max-deviation/mean-shift/zcr-gap features receiving near-zero standardized weights (anomalies not separable in this feature space). The reproduce gate (two identical trainings) is trivially satisfied since training is full-batch deterministic gradient descent with fixed init.
```

```python
"""Feature-statistics family (label-statfeat) for anomaly-type label tasks on fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: full-batch, fixed init, single thread)
Features per window (dequantized x = b*8/255 - 4): mean, std, median, MAD*1.4826 robust sd, max |x-median|,
|mean(2nd half)-mean(1st half)|, mean|diff|, max|diff|, zero-crossing rate halves 1 and 2, |zcr1-zcr2|.
Standardized, then multinomial logistic trained with full-batch Adam (class-weighted), L2 1e-4.
Weights: int32 magic 0x46455431, F, C; float32 mu[F], sd[F], W[C][F] row-major, b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x46455431
LR, L2, STEPS = 0.05, 1e-4, 4000


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    med = np.median(x, axis=1)
    dev = np.abs(x - med[:, None])
    rsd = np.median(dev, axis=1) * 1.4826 + 1e-9
    d1 = np.abs(np.diff(x, axis=1))
    s = x > 0.0
    h = x.shape[1] // 2
    z1 = np.mean(s[:, 1:h] != s[:, :h - 1], axis=1)
    z2 = np.mean(s[:, h + 1:] != s[:, h:d and x.shape[1] - 1] if False else s[:, h + 1:] != s[:, h:x.shape[1] - 1], axis=1)
    f = np.stack([
        x.mean(1),
        x.std(1),
        med,
        rsd,
        dev.max(1),
        np.abs(x[:, h:].mean(1) - x[:, :h].mean(1)),
        d1.mean(1),
        d1.max(1),
        z1,
        z2,
        np.abs(z1 - z2),
    ], axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = len(Z)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    cw = n / (C * np.maximum(cnt, 1.0))
    W = np.zeros((nf, C))
    b = np.zeros(C)
    m = np.zeros_like(W); v = np.zeros_like(W)
    mb = np.zeros(C); vb = np.zeros(C)
    idx = np.arange(n)
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[idx, y] -= 1.0
        P *= cw[y][:, None]
        gW = Z.T @ P / n + L2 * W
        gb = P.sum(0) / n
        m = 0.9 * m + 0.1 * gW; v = 0.999 * v + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, nf, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statfeat: robust per-window statistics + linear classifier.
 * ./infer weights.bin in.rec N  -> one byte (argmax class, first max wins) per record.
 * Weights: int32 magic 0x46455431, F, C; float32 mu[F], sd[F], W[C*F], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median_of(double *a, int n) { /* sorts a in place */
    qsort(a, n, sizeof(double), cmpd);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "FET1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[2];
    memcpy(hd, wb + 4, 8);
    int F = hd[0], C = hd[1];
    if (F < 1 || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * F + (long)C * F + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    double *xd = malloc(sizeof(double) * 64), *tmp = malloc(sizeof(double) * 64);
    if (!sc || !xd || !tmp) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 8 || k > 64 || (k & 1)) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        int d = (int)k, h = d / 2;
        double mean = 0.0;
        for (int j = 0; j < d; j++) { xd[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += xd[j]; }
        mean /= d;
        double var = 0.0;
        for (int j = 0; j < d; j++) var += (xd[j] - mean) * (xd[j] - mean);
        double std = sqrt(var / d);
        memcpy(tmp, xd, sizeof(double) * d);
        double med = median_of(tmp, d);
        for (int j = 0; j < d; j++) tmp[j] = fabs(xd[j] - med);
        double rsd = median_of(tmp, d) * 1.4826 + 1e-9, maxdev = 0.0;
        for (int j = 0; j < d; j++) if (tmp[j] > maxdev) maxdev = tmp[j];
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < h; j++) m1 += xd[j];
        for (int j = h; j < d; j++) m2 += xd[j];
        m1 /= h; m2 /= (d - h);
        double md1 = 0.0, xd1 = 0.0;
        for (int j = 1; j < d; j++) {
            double a = fabs(xd[j] - xd[j - 1]);
            md1 += a;
            if (a > xd1) xd1 = a;
        }
        md1 /= (d - 1);
        double z1 = 0.0, z2 = 0.0;
        for (int j = 1; j < h; j++) if ((xd[j] > 0) != (xd[j - 1] > 0)) z1 += 1.0;
        for (int j = h + 1; j < d; j++) if ((xd[j] > 0) != (xd[j - 1] > 0)) z2 += 1.0;
        z1 /= (h - 1); z2 /= (d - h - 1);
        double fv[11] = {mean, std, med, rsd, maxdev, fabs(m2 - m1), md1, xd1, z1, z2, fabs(z1 - z2)};
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F && j < 11; j++)
                s += ((fv[j] - (double)mu[j]) / (double)sd[j]) * (double)W[(long)c * F + j];
            for (int j = 11; j < F; j++) s += (0.0 - (double)mu[j]) / (double)sd[j] * (double)W[(long)c * F + j];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```