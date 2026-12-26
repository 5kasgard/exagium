```hypothesis
Family: label-featlin — engineered time-series features + weighted logistic regression (own weights format, features recomputed in C).
Why: the three anomaly types (point spike, level shift, frequency change) are each nearly linearly separable in cheap statistics of the window: max |y - median| and max |first difference| catch spikes; the first/second-half mean gap catches level shifts; short-lag autocorrelation ratios and second-difference energy catch frequency changes. The byte-encoded sinusoid carries no pixel-like structure, so a 14-feature linear model on well-chosen statistics should beat the ~2900-feature table-linear family while being far less prone to fitting quantization noise. Class weighting handles the 10/90 imbalance.
Failure mode: if dev accuracy of the feature-linear model is below label-linear's, the sinusoid statistics were misspecified and the family should be dropped.
```

```python
"""Feature-linear family for the anomaly task (label-featlin).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG needed)
Engineered per-window statistics of the dequantized 64-sample series (spike / level-shift /
frequency-change detectors), z-scored, then class-weighted logistic regression trained with
full-batch Adam. Weights format: int32 magic 0x46454C31, d, F, C; float32 mu[F], sd[F],
W[F][C], b[C]. infer.c recomputes the same features in double precision."""
import json, struct, sys

import numpy as np

MAGIC = 0x46454C31
LR, EPOCHS, L2 = 0.05, 400, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(y, axis=1)
    d2 = np.diff(y, 2, axis=1)
    med = np.median(y, axis=1, keepdims=True)
    n = y.shape[1]
    mean = y.mean(1)
    sq = np.sqrt(np.maximum((y * y).mean(1) - mean * mean, 0.0))
    return np.column_stack([
        mean,                                    # 0 mean
        sq,                                      # 1 std
        y.min(1),                                # 2 min
        y.max(1),                                # 3 max
        np.abs(d1).max(1),                       # 4 max |first diff|  (spike)
        np.abs(d1).mean(1),                      # 5 mean |first diff|
        np.abs(d2).max(1),                       # 6 max |second diff| (spike/freq)
        np.abs(d2).mean(1),                      # 7 mean |second diff|
        np.abs(y[:, n // 2:].mean(1) - y[:, :n // 2].mean(1)),  # 8 half-mean gap (level shift)
        np.abs(y - med).max(1),                  # 9 max |y - median|  (spike)
        (y[:, :n - 8] * y[:, 8:]).sum(1) / n,    # 10 lag-8 autocorr   (frequency)
        (y[:, :n - 2] * y[:, 2:]).sum(1) / n,    # 11 lag-2 autocorr
        (y[:, :n - 1] * y[:, 1:]).sum(1) / n,    # 12 lag-1 autocorr
        np.abs(y).max(1),                        # 13 max |y|
    ])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Ftr = features(X)
    n = len(y)
    mu = Ftr.mean(0)
    sd = Ftr.std(0)
    sd[sd == 0.0] = 1.0
    Z = ((Ftr - mu) / sd).astype(np.float64)
    p = max(int((y == 1).sum()), 1)
    wp = 0.5 / (p / n)
    wn = 0.5 / (max(n - p, 1) / n)
    sw = np.where(y == 1, wp, wn)
    W = np.zeros((Z.shape[1], C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    swsum = sw.sum()
    idx = np.arange(n)
    for t in range(1, EPOCHS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        P[idx, y] -= 1.0
        P *= (sw / swsum)[:, None]
        gW = Z.T @ P + L2 * W
        gb = P.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, X.shape[1], Z.shape[1], C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-linear (label-featlin): ./infer weights.bin in.rec N
 * Reads int32 header (magic 0x46454C31, d, F, C), float32 mu[F], sd[F], W[F][C], b[C].
 * Recomputes the 14 window statistics (same order/formulas as train.py) in double,
 * z-scores them, takes the argmax logit (first max wins), writes one byte per record. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median(double *v, int n) { /* numpy median: mean of two middle for even n */
    qsort(v, n, sizeof(double), cmpd);
    return n & 1 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t d     = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t F     = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    int32_t C     = wb[12] | wb[13] << 8 | wb[14] << 16 | (int32_t)wb[15] << 24;
    if (magic != 0x46454C31 || d != 64 || F != 14 || C < 2 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double y[64], med[64], f[14];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0.0, sq = 0.0;
        for (int j = 0; j < d; j++) { y[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += y[j]; }
        mean /= d;
        for (int j = 0; j < d; j++) sq += (y[j] - mean) * (y[j] - mean);
        double sdv = sqrt(sq / d);
        double mind = y[0], maxd = y[0], amax = 0.0;
        for (int j = 1; j < d; j++) {
            if (y[j] < mind) mind = y[j];
            if (y[j] > maxd) maxd = y[j];
            if (fabs(y[j]) > amax) amax = fabs(y[j]);
        }
        double a1m = 0.0, a1x = 0.0, a2m = 0.0, a2x = 0.0;
        for (int j = 0; j + 1 < d; j++) {
            double a = fabs(y[j + 1] - y[j]);
            a1m += a; if (a > a1x) a1x = a;
        }
        a1m /= d - 1;
        for (int j = 0; j + 2 < d; j++) {
            double a = fabs(y[j + 2] - 2.0 * y[j + 1] + y[j]);
            a2m += a; if (a > a2x) a2x = a;
        }
        a2m /= d - 2;
        double hmean = 0.0;
        for (int j = d / 2; j < d; j++) hmean += y[j];
        hmean /= d - d / 2;
        memcpy(med, y, sizeof(double) * d);
        double m = median(med, d), mdev = 0.0;
        for (int j = 0; j < d; j++) { double a = fabs(y[j] - m); if (a > mdev) mdev = a; }
        double c8 = 0.0, c2 = 0.0, c1 = 0.0;
        for (int j = 0; j + 8 < d; j++) c8 += y[j] * y[j + 8];
        for (int j = 0; j + 2 < d; j++) c2 += y[j] * y[j + 2];
        for (int j = 0; j + 1 < d; j++) c1 += y[j] * y[j + 1];
        f[0] = mean; f[1] = sdv; f[2] = mind; f[3] = maxd;
        f[4] = a1x; f[5] = a1m; f[6] = a2x; f[7] = a2m;
        f[8] = fabs(hmean - mean); f[9] = mdev;
        f[10] = c8 / d; f[11] = c2 / d; f[12] = c1 / d; f[13] = amax;
        int best = 0; double bs = 0.0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++)
                s += ((f[j] - (double)mu[j]) / (double)sd[j]) * (double)W[(long)j * C + c];
            if (c == 0 || s > bs) { bs = s; best = c; }
        }
        unsigned char out = (unsigned char)best;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```