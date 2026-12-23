```hypothesis
Family: label-tsfeat (time-series feature linear). Computes 16 hand-crafted features per 64-sample window (mean, std, spike max/min, level-shift contrasts, autocorrelations at lags 1,2,4,8,16,32, first/second difference energies, skewness, kurtosis) and trains a logistic regression. The anomalies (spike, level shift, frequency change) directly affect these statistics, so a linear model on them should outperform per-byte linear. If dev accuracy ≤ label-linear, the feature set misses key discriminants.
```
```python
"""label-tsfeat: time-series feature linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x5453464C, int32 d, H, C; float32 mean[d], std[d], W[d*C], b[C] (H=0)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5453464C  # 'TSFL'
D_FEAT = 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X_uint8):
    """X_uint8: (n, 64) uint8 -> (n, D_FEAT) float32"""
    n = X_uint8.shape[0]
    # convert to float32 in [-4, 4]
    x = (X_uint8.astype(np.float32) / 255.0) * 8.0 - 4.0  # (n,64)
    feat = np.zeros((n, D_FEAT), dtype=np.float32)
    # 0: mean
    feat[:, 0] = x.mean(axis=1)
    # 1: std
    feat[:, 1] = x.std(axis=1)
    # 2: max - mean (positive spike)
    feat[:, 2] = x.max(axis=1) - feat[:, 0]
    # 3: mean - min (negative spike)
    feat[:, 3] = feat[:, 0] - x.min(axis=1)
    # 4: mean first half - mean second half
    feat[:, 4] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    # 5: mean first quarter - mean last quarter
    feat[:, 5] = x[:, :16].mean(axis=1) - x[:, 48:].mean(axis=1)
    # autocorrelations at lags 1,2,4,8,16,32
    lags = [1, 2, 4, 8, 16, 32]
    for idx, lag in enumerate(lags):
        x1 = x[:, :-lag]
        x2 = x[:, lag:]
        num = (x1 * x2).mean(axis=1)
        den = (x * x).mean(axis=1)
        feat[:, 6 + idx] = num / (den + 1e-8)
    # 12: sum of squared first differences
    diff1 = x[:, 1:] - x[:, :-1]
    feat[:, 12] = (diff1 * diff1).sum(axis=1)
    # 13: sum of squared second differences
    diff2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    feat[:, 13] = (diff2 * diff2).sum(axis=1)
    # 14: skewness
    m3 = ((x - feat[:, 0:1]) ** 3).mean(axis=1)
    feat[:, 14] = m3 / (feat[:, 1] ** 3 + 1e-8)
    # 15: kurtosis (excess)
    m4 = ((x - feat[:, 0:1]) ** 4).mean(axis=1)
    feat[:, 15] = m4 / (feat[:, 1] ** 4 + 1e-8) - 3.0
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # compute features
    Z = compute_features(X_bytes)  # (n, D_FEAT)
    # standardize
    mean = Z.mean(axis=0).astype(np.float32)
    std = Z.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((Z - mean) / std).astype(np.float32)

    n, d = Z.shape
    assert d == D_FEAT

    rng = np.random.default_rng(SEED)
    # linear model: W (d, C), b (C)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, d, 0, C)
    out += mean.tobytes() + std.tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tsfeat inference: ./infer weights.bin in.rec N
 * Computes 16 time-series features, standardizes, linear classification. */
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

#define D_FEAT 16
#define WIN_LEN 64

static void compute_features(const unsigned char *x_u8, float *feat, const float *mean, const float *std) {
    /* convert to float in [-4,4] */
    float x[WIN_LEN];
    for (int i = 0; i < WIN_LEN; i++) x[i] = (x_u8[i] / 255.0f) * 8.0f - 4.0f;

    /* 0: mean */
    float sum = 0.0f;
    for (int i = 0; i < WIN_LEN; i++) sum += x[i];
    float mu = sum / WIN_LEN;
    feat[0] = mu;

    /* 1: std */
    float var = 0.0f;
    for (int i = 0; i < WIN_LEN; i++) { float d = x[i] - mu; var += d * d; }
    var /= WIN_LEN;
    float sigma = sqrtf(var);
    feat[1] = sigma;

    /* 2: max - mean, 3: mean - min */
    float xmax = x[0], xmin = x[0];
    for (int i = 1; i < WIN_LEN; i++) {
        if (x[i] > xmax) xmax = x[i];
        if (x[i] < xmin) xmin = x[i];
    }
    feat[2] = xmax - mu;
    feat[3] = mu - xmin;

    /* 4: mean first half - mean second half */
    float sum1 = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 32; i++) sum1 += x[i];
    for (int i = 32; i < 64; i++) sum2 += x[i];
    feat[4] = sum1 / 32.0f - sum2 / 32.0f;

    /* 5: mean first quarter - mean last quarter */
    float sumq1 = 0.0f, sumq4 = 0.0f;
    for (int i = 0; i < 16; i++) sumq1 += x[i];
    for (int i = 48; i < 64; i++) sumq4 += x[i];
    feat[5] = sumq1 / 16.0f - sumq4 / 16.0f;

    /* autocorrelations at lags 1,2,4,8,16,32 */
    int lags[6] = {1, 2, 4, 8, 16, 32};
    for (int li = 0; li < 6; li++) {
        int lag = lags[li];
        float num = 0.0f;
        for (int i = 0; i < WIN_LEN - lag; i++) num += x[i] * x[i + lag];
        num /= (WIN_LEN - lag);
        feat[6 + li] = num / (var + 1e-8f);
    }

    /* 12: sum of squared first differences */
    float ssd1 = 0.0f;
    for (int i = 1; i < WIN_LEN; i++) {
        float d = x[i] - x[i - 1];
        ssd1 += d * d;
    }
    feat[12] = ssd1;

    /* 13: sum of squared second differences */
    float ssd2 = 0.0f;
    for (int i = 2; i < WIN_LEN; i++) {
        float d = x[i] - 2.0f * x[i - 1] + x[i - 2];
        ssd2 += d * d;
    }
    feat[13] = ssd2;

    /* 14: skewness */
    float m3 = 0.0f;
    for (int i = 0; i < WIN_LEN; i++) {
        float d = x[i] - mu;
        m3 += d * d * d;
    }
    m3 /= WIN_LEN;
    feat[14] = m3 / (sigma * sigma * sigma + 1e-8f);

    /* 15: kurtosis (excess) */
    float m4 = 0.0f;
    for (int i = 0; i < WIN_LEN; i++) {
        float d = x[i] - mu;
        float d2 = d * d;
        m4 += d2 * d2;
    }
    m4 /= WIN_LEN;
    feat[15] = m4 / (var * var + 1e-8f) - 3.0f;

    /* standardize */
    for (int i = 0; i < D_FEAT; i++) {
        feat[i] = (feat[i] - mean[i]) / std[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x5453464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != D_FEAT || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2L * d + (long)d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W = std + d;
    const float *b = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[D_FEAT];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != WIN_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, WIN_LEN); return 3; }
        compute_features(xi, feat, mean, std);
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < d; j++) sum += feat[j] * W[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```