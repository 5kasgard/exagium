```hypothesis
Family: label-stat (16 statistical features + linear classifier). Anomalies in noisy sinusoids (spikes, level shifts, frequency changes) create sharp signatures in differences, moments, and autocorrelations that a per-byte linear model misses. A linear model on 16 handcrafted features (mean, std, min, max, range, mean/max/std of 1st/2nd differences, skew, kurtosis, lag-1/2/3 autocorr) should exceed label-linear accuracy with ~200x fewer weights and lower CPU cost. Failure: dev accuracy ≤ label-linear or instructions/item ≥ label-linear.
```
```python
"""label-stat: statistical features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (16): mean, std, min, max, range, mean|diff1|, max|diff1|, std(diff1),
  mean|diff2|, max|diff2|, std(diff2), skew, kurtosis, ac1, ac2, ac3.
Linear softmax (2 classes) trained with Adam (seed 1, lr 3e-3, L2 1e-4, batch 64, 100 epochs).
Exports: magic 0x53544154, n_feat=16, n_class=2, feat_mean[16], feat_std[16], W[16][2], b[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT, N_CLASS = 16, 2
MAGIC = 0x53544154  # "STAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8 -> (n, 16) float32
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    Xf = X.astype(np.float32)
    # 0: mean, 1: std, 2: min, 3: max, 4: range
    f[:, 0] = Xf.mean(axis=1)
    f[:, 1] = Xf.std(axis=1)
    f[:, 2] = Xf.min(axis=1)
    f[:, 3] = Xf.max(axis=1)
    f[:, 4] = f[:, 3] - f[:, 2]
    # first differences (63)
    diff1 = Xf[:, 1:] - Xf[:, :-1]
    abs1 = np.abs(diff1)
    f[:, 5] = abs1.mean(axis=1)          # mean|diff1|
    f[:, 6] = abs1.max(axis=1)           # max|diff1|
    f[:, 7] = diff1.std(axis=1)          # std(diff1)
    # second differences (62)
    diff2 = Xf[:, 2:] - 2*Xf[:, 1:-1] + Xf[:, :-2]
    abs2 = np.abs(diff2)
    f[:, 8] = abs2.mean(axis=1)          # mean|diff2|
    f[:, 9] = abs2.max(axis=1)           # max|diff2|
    f[:, 10] = diff2.std(axis=1)         # std(diff2)
    # moments
    mu = f[:, 0:1]
    centered = Xf - mu
    m2 = (centered**2).mean(axis=1)
    m3 = (centered**3).mean(axis=1)
    m4 = (centered**4).mean(axis=1)
    f[:, 11] = m3 / (m2**1.5 + 1e-8)     # skew
    f[:, 12] = m4 / (m2**2 + 1e-8) - 3   # kurtosis
    # autocorrelations
    f[:, 13] = ((Xf[:, :-1] - mu) * (Xf[:, 1:] - mu)).mean(axis=1) / (m2 + 1e-8)   # ac1
    f[:, 14] = ((Xf[:, :-2] - mu) * (Xf[:, 2:] - mu)).mean(axis=1) / (m2 + 1e-8)   # ac2
    f[:, 15] = ((Xf[:, :-3] - mu) * (Xf[:, 3:] - mu)).mean(axis=1) / (m2 + 1e-8)   # ac3
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert card["classes"] == N_CLASS and X.shape[1] == 64

    F = compute_features(X)  # (n, 16)
    # standardize on training set
    fmean = F.mean(axis=0).astype(np.float32)
    fstd = F.std(axis=0).astype(np.float32)
    F = (F - fmean) / (fstd + 1e-8)

    n, k = F.shape
    rng = np.random.default_rng(SEED)
    # linear softmax: W (k, C), b (C,)
    W = (rng.uniform(-1, 1, (k, N_CLASS)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(N_CLASS, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = F[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # export: magic, n_feat, n_class, fmean[16], fstd[16], W[16][2], b[2]
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASS)
    out += fmean.astype("<f4").tobytes()
    out += fstd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()   # row-major (16, 2)
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-stat infer: ./infer weights.bin in.rec N
 * Computes 16 statistical features per 64-byte window, standardizes, applies linear classifier. */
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

static void compute_features(const unsigned char *x, float *feat, const float *fmean, const float *fstd) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += xf[i];
    float mean = sum / 64.0f;

    float var = 0.0f, m3 = 0.0f, m4 = 0.0f;
    float minv = xf[0], maxv = xf[0];
    for (int i = 0; i < 64; i++) {
        float c = xf[i] - mean;
        var += c * c;
        m3 += c * c * c;
        m4 += c * c * c * c;
        if (xf[i] < minv) minv = xf[i];
        if (xf[i] > maxv) maxv = xf[i];
    }
    var /= 64.0f;
    float std = sqrtf(var + 1e-8f);
    m3 /= 64.0f; m4 /= 64.0f;

    float diff1[63], abs1[63];
    float sum_abs1 = 0.0f, max_abs1 = 0.0f, diff1_mean = 0.0f, diff1_var = 0.0f;
    for (int i = 0; i < 63; i++) {
        diff1[i] = xf[i+1] - xf[i];
        abs1[i] = fabsf(diff1[i]);
        sum_abs1 += abs1[i];
        if (abs1[i] > max_abs1) max_abs1 = abs1[i];
        diff1_mean += diff1[i];
    }
    diff1_mean /= 63.0f;
    for (int i = 0; i < 63; i++) { float c = diff1[i] - diff1_mean; diff1_var += c * c; }
    diff1_var /= 63.0f;
    float diff1_std = sqrtf(diff1_var + 1e-8f);

    float diff2[62], abs2[62];
    float sum_abs2 = 0.0f, max_abs2 = 0.0f, diff2_mean = 0.0f, diff2_var = 0.0f;
    for (int i = 0; i < 62; i++) {
        diff2[i] = xf[i+2] - 2.0f*xf[i+1] + xf[i];
        abs2[i] = fabsf(diff2[i]);
        sum_abs2 += abs2[i];
        if (abs2[i] > max_abs2) max_abs2 = abs2[i];
        diff2_mean += diff2[i];
    }
    diff2_mean /= 62.0f;
    for (int i = 0; i < 62; i++) { float c = diff2[i] - diff2_mean; diff2_var += c * c; }
    diff2_var /= 62.0f;
    float diff2_std = sqrtf(diff2_var + 1e-8f);

    float lag1_num = 0.0f, lag2_num = 0.0f, lag3_num = 0.0f;
    for (int i = 0; i < 63; i++) lag1_num += (xf[i] - mean) * (xf[i+1] - mean);
    lag1_num /= 63.0f;
    for (int i = 0; i < 62; i++) lag2_num += (xf[i] - mean) * (xf[i+2] - mean);
    lag2_num /= 62.0f;
    for (int i = 0; i < 61; i++) lag3_num += (xf[i] - mean) * (xf[i+3] - mean);
    lag3_num /= 61.0f;

    float skew = m3 / (var * std + 1e-8f);
    float kurt = m4 / (var * var + 1e-8f) - 3.0f;
    float ac1 = lag1_num / (var + 1e-8f);
    float ac2 = lag2_num / (var + 1e-8f);
    float ac3 = lag3_num / (var + 1e-8f);

    float raw[16] = {mean, std, minv, maxv, maxv - minv,
                     sum_abs1/63.0f, max_abs1, diff1_std,
                     sum_abs2/62.0f, max_abs2, diff2_std,
                     skew, kurt, ac1, ac2, ac3};
    for (int i = 0; i < 16; i++) feat[i] = (raw[i] - fmean[i]) / (fstd[i] + 1e-8f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x53544154 || hd[1] != 16 || hd[2] != 2) { fprintf(stderr, "bad weights header\n"); return 3; }
    if (nw != 12 + 16*4*2 + 16*2*4 + 2*4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fmean = (const float *)(hd + 3);
    const float *fstd = fmean + 16;
    const float *W = fstd + 16;          // 16 x 2 row-major
    const float *b = W + 32;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat, fmean, fstd);
        score[0] = b[0]; score[1] = b[1];
        for (int j = 0; j < 16; j++) {
            score[0] += feat[j] * W[j*2 + 0];
            score[1] += feat[j] * W[j*2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```