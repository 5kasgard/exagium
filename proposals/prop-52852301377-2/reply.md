```hypothesis
Family: label-tsfeat (time-series feature extractor + linear head).
Why: The anomalies (spike, level shift, frequency change) manifest in global statistics (mean, variance, autocorrelation) rather than per-byte patterns. A linear model on 7 handcrafted features captures these with far fewer parameters than label-linear's 64×256 lookup tables, yielding higher accuracy at lower CPU cost.
Failure sign: If dev accuracy ≤ label-linear (once baseline is recorded) or instructions/item exceed label-linear, the feature set is insufficient or infer.c overhead too high.
```
```python
"""label-tsfeat: time-series feature extractor + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Features per 64-byte window (uint8 0..255):
  0 mean, 1 variance, 2 max, 3 min, 4 autocorr lag1, 5 autocorr lag2, 6 mean abs diff.
Standardized on training set. Logistic regression via Adam (seed 1, lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n))).
Weights format (little-endian):
  magic 0x54534631 ('TSF1'), int32 d=64, int32 F=7, int32 C=2,
  float32 feat_mean[F], feat_std[F], weight[F][C], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534631
F = 7  # number of features
C = 2  # classes


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float64)
    feat = np.zeros((n, F), dtype=np.float64)
    # mean
    feat[:, 0] = x.mean(axis=1)
    # variance
    feat[:, 1] = x.var(axis=1)
    # max
    feat[:, 2] = x.max(axis=1)
    # min
    feat[:, 3] = x.min(axis=1)
    # autocorr lag1
    xm = x - feat[:, 0:1]
    num1 = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1)
    feat[:, 4] = np.where(den > 0, num1 / den, 0.0)
    # autocorr lag2
    num2 = (xm[:, :-2] * xm[:, 2:]).sum(axis=1)
    feat[:, 5] = np.where(den > 0, num2 / den, 0.0)
    # mean absolute first difference
    feat[:, 6] = np.abs(np.diff(x, axis=1)).mean(axis=1)
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # compute features
    Z = compute_features(X)
    # standardize
    fmean = Z.mean(axis=0)
    fstd = Z.std(axis=0)
    fstd[fstd == 0] = 1.0
    Z = (Z - fmean) / fstd
    Z = Z.astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, 64, F, C)
    out += fmean.astype("<f4").tobytes()
    out += fstd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tsfeat infer: ./infer weights.bin in.rec N
 * Computes 7 features per 64-byte window, normalizes, linear classification. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x54534631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 7 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (F * 2 + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *fmean = (const float *)(hd + 4);
    const float *fstd  = fmean + F;
    const float *W     = fstd + F;
    const float *bias  = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[7], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // compute features on uint8 bytes
        double sum = 0.0, sum2 = 0.0;
        int maxv = 0, minv = 255;
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            sum += v;
            sum2 += (double)v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        double mean = sum / d;
        double var = sum2 / d - mean * mean;
        if (var < 0) var = 0; // numerical

        // autocorr lag1, lag2
        double num1 = 0.0, num2 = 0.0, den = 0.0;
        for (int j = 0; j < d; j++) {
            double dm = xi[j] - mean;
            den += dm * dm;
            if (j + 1 < d) num1 += dm * (xi[j + 1] - mean);
            if (j + 2 < d) num2 += dm * (xi[j + 2] - mean);
        }
        double ac1 = (den > 0) ? num1 / den : 0.0;
        double ac2 = (den > 0) ? num2 / den : 0.0;

        // mean absolute diff
        double mad = 0.0;
        for (int j = 0; j < d - 1; j++) mad += fabs((double)xi[j + 1] - xi[j]);
        mad /= (d - 1);

        feat[0] = (float)mean;
        feat[1] = (float)var;
        feat[2] = (float)maxv;
        feat[3] = (float)minv;
        feat[4] = (float)ac1;
        feat[5] = (float)ac2;
        feat[6] = (float)mad;

        // normalize and linear
        for (int c = 0; c < C; c++) score[c] = bias[c];
        for (int f = 0; f < F; f++) {
            float z = (feat[f] - fmean[f]) / fstd[f];
            for (int c = 0; c < C; c++) score[c] += z * W[f * C + c];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```