```hypothesis
Family: label-stat (statistical features + logistic regression).
Why: The anomalies (spike, level shift, frequency change) manifest in simple statistics of the 64-sample window: mean/shift, variance/spike, autocorrelation/frequency, zero-crossings/frequency, extremes/spike. A linear model on 10 handcrafted features captures these better than a per-byte linear model (16k weights) and is far cheaper. Training is a tiny logistic regression (deterministic Adam). Inference computes 10 features in ~200 integer/float ops.
Failure signal: Dev accuracy ≤ label-linear (≈baseline) or feature computation in C diverges from Python (non-deterministic).
```

```python
"""label-stat: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (10): mean, std, min, max, autocorr_lag1, zero_cross_rate, mean_abs_diff1, skewness, kurtosis, extreme_count.
Exports: magic 0x53544154, F=10, C=2; float32 feature_mean[F], feature_std[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 10  # number of features
C = 2   # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # inverse of (x+4)/8*255 rounded/clipped to 0..255
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n, d = X_bytes.shape
    X = bytes_to_float(X_bytes)  # (n, 64) float32 in [-4, 4]
    feats = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        x = X[i]
        mu = x.mean()
        sd = x.std()
        feats[i, 0] = mu
        feats[i, 1] = sd
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        # autocorrelation lag 1
        if sd > 1e-6:
            feats[i, 4] = np.corrcoef(x[:-1], x[1:])[0, 1]
        else:
            feats[i, 4] = 0.0
        # zero crossing rate (after subtracting mean)
        xc = x - mu
        crossings = ((xc[:-1] * xc[1:]) < 0).sum()
        feats[i, 5] = crossings / (d - 1)
        # mean absolute first difference
        feats[i, 6] = np.abs(np.diff(x)).mean()
        # skewness
        if sd > 1e-6:
            feats[i, 7] = ((x - mu) ** 3).mean() / (sd ** 3)
        else:
            feats[i, 7] = 0.0
        # kurtosis (excess)
        if sd > 1e-6:
            feats[i, 8] = ((x - mu) ** 4).mean() / (sd ** 4) - 3.0
        else:
            feats[i, 8] = 0.0
        # extreme count: |x - mu| > 3*sd
        if sd > 1e-6:
            feats[i, 9] = np.sum(np.abs(x - mu) > 3 * sd)
        else:
            feats[i, 9] = 0.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Compute features
    Z = compute_features(X_bytes)  # (n, F)

    # Normalize features using training statistics
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std < 1e-6] = 1.0
    Z = (Z - feat_mean) / feat_std  # (n, F)

    rng = np.random.default_rng(SEED)
    # Logistic regression weights: W[F, C], b[C]
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, F, C, feat_mean[F], feat_std[F], W[F*C], b[C]
    magic = 0x53544154  # 'STAT'
    out = struct.pack("<3i", magic, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-stat infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized samples). Output: 1 byte class (0 or 1).
 * Weights format: magic(0x53544154), F=10, C=2, feat_mean[F], feat_std[F], W[F*C], b[C] all float32 LE. */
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

// convert quantized byte to float: (b/255)*8 - 4
static inline float byte_to_float(unsigned char b) {
    return (b / 255.0f) * 8.0f - 4.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x53544154) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 10 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + 4L * (F + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = byte_to_float(xi[j]);

        // Compute features
        float sum = 0.0f, sum2 = 0.0f;
        float minv = xf[0], maxv = xf[0];
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v;
            sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        float sd = var > 0 ? sqrtf(var) : 0.0f;

        feat[0] = mean;
        feat[1] = sd;
        feat[2] = minv;
        feat[3] = maxv;

        // autocorr lag 1
        float ac1 = 0.0f;
        if (sd > 1e-6f) {
            float num = 0.0f;
            for (int j = 0; j < 63; j++) num += (xf[j] - mean) * (xf[j+1] - mean);
            ac1 = num / (63.0f * var);
        }
        feat[4] = ac1;

        // zero crossing rate
        int crossings = 0;
        for (int j = 0; j < 63; j++) {
            float a = xf[j] - mean;
            float b = xf[j+1] - mean;
            if (a * b < 0) crossings++;
        }
        feat[5] = crossings / 63.0f;

        // mean absolute first difference
        float mad1 = 0.0f;
        for (int j = 0; j < 63; j++) mad1 += fabsf(xf[j+1] - xf[j]);
        feat[6] = mad1 / 63.0f;

        // skewness
        float skew = 0.0f;
        if (sd > 1e-6f) {
            float m3 = 0.0f;
            for (int j = 0; j < 64; j++) {
                float d = xf[j] - mean;
                m3 += d * d * d;
            }
            skew = (m3 / 64.0f) / (sd * sd * sd);
        }
        feat[7] = skew;

        // kurtosis (excess)
        float kurt = 0.0f;
        if (sd > 1e-6f) {
            float m4 = 0.0f;
            for (int j = 0; j < 64; j++) {
                float d = xf[j] - mean;
                float d2 = d * d;
                m4 += d2 * d2;
            }
            kurt = (m4 / 64.0f) / (var * var) - 3.0f;
        }
        feat[8] = kurt;

        // extreme count: |x - mean| > 3*sd
        int extreme = 0;
        if (sd > 1e-6f) {
            float thresh = 3.0f * sd;
            for (int j = 0; j < 64; j++) {
                if (fabsf(xf[j] - mean) > thresh) extreme++;
            }
        }
        feat[9] = (float)extreme;

        // Normalize
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // Linear scores
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < F; f++) s += feat[f] * W[f * C + c];
            score[c] = s;
        }

        // Argmax (first max wins)
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```