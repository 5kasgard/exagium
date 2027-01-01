```hypothesis
Family: anofeat2 — handcrafted statistical features + logistic regression.
Why: The anomalies (spike, level shift, frequency change) manifest in simple statistics: mean shift between halves, outlier counts, autocorrelation changes, zero-crossing rate. A linear model on 23 such features is extremely fast at inference and has proven strong (anofeat 0.9815). This version uses a richer feature set and per-feature z-scoring, aiming to beat label-linear (0.9695) and approach the best (0.988) at a fraction of the cost.
Failure signal: If dev accuracy ≤ 0.9695 or inference cost > 5000 instructions/item, the feature set is insufficient or too heavy.
```

```python
"""anofeat2: handcrafted features for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x414E4F46, n_feat, n_class, reserved; float32 feat_mean[n_feat], feat_std[n_feat], weight[n_feat*n_class], bias[n_class]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # "ANOF"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x_bytes):
    """x_bytes: uint8 array of length 64. Returns float32 feature vector."""
    x = (x_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # dequantize to [-4,4]
    n = len(x)
    feats = []
    mean = x.mean()
    std = x.std() + 1e-6
    feats.append(mean)
    feats.append(std)
    half = n // 2
    mean_first = x[:half].mean()
    mean_second = x[half:].mean()
    feats.append(mean_first)
    feats.append(mean_second)
    feats.append(mean_second - mean_first)  # level shift
    feats.append(x.max())
    feats.append(x.min())
    feats.append(x.max() - x.min())
    # max absolute deviation from mean
    feats.append(np.abs(x - mean).max())
    # outlier counts (> mean +/- 2*std)
    feats.append(np.sum(x > mean + 2*std))
    feats.append(np.sum(x < mean - 2*std))
    # autocorrelations at lags 1..4
    xc = x - mean
    var = np.sum(xc * xc)
    for lag in (1,2,3,4):
        if lag < n:
            corr = np.sum(xc[:-lag] * xc[lag:]) / (var + 1e-6)
        else:
            corr = 0.0
        feats.append(corr)
    # zero crossing rate
    zc = np.sum((xc[:-1] * xc[1:]) < 0) / (n - 1)
    feats.append(zc)
    # variance of halves
    var_first = x[:half].var()
    var_second = x[half:].var()
    feats.append(var_first)
    feats.append(var_second)
    feats.append(var_second / (var_first + 1e-6))
    # skewness and kurtosis
    m3 = np.mean((xc / std) ** 3)
    m4 = np.mean((xc / std) ** 4) - 3.0
    feats.append(m3)
    feats.append(m4)
    # max and mean absolute difference
    diff = np.abs(np.diff(x))
    feats.append(diff.max())
    feats.append(diff.mean())
    return np.array(feats, dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    n = len(train_in)
    assert all(len(r) == d for r in train_in)
    assert all(len(r) == 1 for r in train_key)
    y = np.array([r[0] for r in train_key], dtype=np.int64)

    # Extract features for all training samples
    X_feat = np.stack([extract_features(np.frombuffer(r, dtype=np.uint8)) for r in train_in])
    n_feat = X_feat.shape[1]

    # Normalize features using training statistics
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0) + 1e-6
    Z = (X_feat - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # Linear model: W [n_feat, C], b [C]
    W = (rng.uniform(-1, 1, (n_feat, C)) * math.sqrt(6.0 / n_feat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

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

    # Write weights file
    out = struct.pack("<4i", MAGIC, n_feat, C, 0)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()  # row-major: [n_feat * C]
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* anofeat2 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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

/* Compute 23 features from 64-byte window (uint8). Output into float feat[23]. */
static void compute_features(const unsigned char *x_bytes, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (x_bytes[i] / 255.0f) * 8.0f - 4.0f;

    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; var += d * d; }
    var /= 64.0f;
    float std = sqrtf(var) + 1e-6f;

    float mean_first = 0.0f, mean_second = 0.0f;
    for (int i = 0; i < 32; i++) mean_first += x[i];
    for (int i = 32; i < 64; i++) mean_second += x[i];
    mean_first /= 32.0f; mean_second /= 32.0f;

    float max_val = x[0], min_val = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] > max_val) max_val = x[i]; if (x[i] < min_val) min_val = x[i]; }

    float max_abs_dev = 0.0f;
    int outliers_upper = 0, outliers_lower = 0;
    for (int i = 0; i < 64; i++) {
        float d = fabsf(x[i] - mean);
        if (d > max_abs_dev) max_abs_dev = d;
        if (x[i] > mean + 2.0f * std) outliers_upper++;
        if (x[i] < mean - 2.0f * std) outliers_lower++;
    }

    float autocorr[4] = {0};
    for (int lag = 1; lag <= 4; lag++) {
        float num = 0.0f;
        for (int i = 0; i < 64 - lag; i++) num += (x[i] - mean) * (x[i+lag] - mean);
        autocorr[lag-1] = num / (var * 64.0f + 1e-6f);
    }

    int zc = 0;
    for (int i = 0; i < 63; i++) if ((x[i] - mean) * (x[i+1] - mean) < 0) zc++;
    float zc_rate = zc / 63.0f;

    float var_first = 0.0f, var_second = 0.0f;
    for (int i = 0; i < 32; i++) { float d = x[i] - mean_first; var_first += d * d; }
    for (int i = 32; i < 64; i++) { float d = x[i] - mean_second; var_second += d * d; }
    var_first /= 32.0f; var_second /= 32.0f;
    float var_ratio = var_second / (var_first + 1e-6f);

    float m3 = 0.0f, m4 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float z = (x[i] - mean) / std;
        float z2 = z * z;
        m3 += z * z2;
        m4 += z2 * z2;
    }
    m3 /= 64.0f; m4 = m4 / 64.0f - 3.0f;

    float max_diff = 0.0f, sum_diff = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = fabsf(x[i] - x[i-1]);
        if (d > max_diff) max_diff = d;
        sum_diff += d;
    }
    float mean_diff = sum_diff / 63.0f;

    int idx = 0;
    feat[idx++] = mean;
    feat[idx++] = std;
    feat[idx++] = mean_first;
    feat[idx++] = mean_second;
    feat[idx++] = mean_second - mean_first;
    feat[idx++] = max_val;
    feat[idx++] = min_val;
    feat[idx++] = max_val - min_val;
    feat[idx++] = max_abs_dev;
    feat[idx++] = (float)outliers_upper;
    feat[idx++] = (float)outliers_lower;
    feat[idx++] = autocorr[0];
    feat[idx++] = autocorr[1];
    feat[idx++] = autocorr[2];
    feat[idx++] = autocorr[3];
    feat[idx++] = zc_rate;
    feat[idx++] = var_first;
    feat[idx++] = var_second;
    feat[idx++] = var_ratio;
    feat[idx++] = m3;
    feat[idx++] = m4;
    feat[idx++] = max_diff;
    feat[idx++] = mean_diff;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 23 || n_class != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * (2L * n_feat + (long)n_feat * n_class + n_class);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *feat_mean = (float *)(hd + 4);
    float *feat_std  = feat_mean + n_feat;
    float *W         = feat_std + n_feat;          // [n_feat * n_class] row-major
    float *bias      = W + (long)n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[23];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // normalize
        for (int f = 0; f < n_feat; f++) feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        // linear scores
        for (int c = 0; c < n_class; c++) scores[c] = bias[c];
        for (int f = 0; f < n_feat; f++) {
            float v = feat[f];
            for (int c = 0; c < n_class; c++) scores[c] += v * W[(long)f * n_class + c];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```