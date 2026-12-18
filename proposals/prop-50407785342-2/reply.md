```hypothesis
Family: label-statlin (statistical logistic regression). Anomalies (spike, level shift, frequency change) strongly affect global statistics of the 64-sample window. A linear model on 8 handcrafted features (mean, std, max, min, max absolute diff, zero crossings, half-window mean diff, sum of squared second differences) captures these patterns with far fewer parameters than per-byte linear weights, yielding higher accuracy at lower inference cost. Failure: if dev accuracy does not beat label-linear, or if the feature set misses the anomaly signatures (e.g., frequency change not captured by these stats).
```

```python
"""label-statlin: logistic regression on 8 handcrafted statistical features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: uint32 magic 0x53544154, int32 n_features (8), int32 n_classes (2),
float32 feature_means[8], float32 feature_stds[8],
float32 W[n_features * n_classes], float32 b[n_classes] (all little-endian)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"
N_FEAT = 8
N_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(x_bytes):
    """x_bytes: bytes of length 64. Returns list of 8 floats."""
    arr = np.frombuffer(x_bytes, dtype=np.uint8).astype(np.float32)
    # 1. mean
    mean = arr.mean()
    # 2. std
    std = arr.std()
    # 3. max
    maxv = arr.max()
    # 4. min
    minv = arr.min()
    # 5. max absolute difference between consecutive samples
    diff = np.abs(np.diff(arr))
    max_abs_diff = diff.max()
    # 6. zero crossings of first differences
    d = np.diff(arr)
    zero_cross = np.sum((d[:-1] * d[1:]) < 0)
    # 7. mean difference between first and second half
    half = len(arr) // 2
    mean_diff = arr[:half].mean() - arr[half:].mean()
    # 8. sum of squared second differences
    d2 = np.diff(arr, n=2)
    sum_sq_d2 = np.sum(d2 * d2)
    return [mean, std, maxv, minv, max_abs_diff, float(zero_cross), mean_diff, sum_sq_d2]


def main():
    card = json.load(open(sys.argv[1]))
    # card["input"]["bytes"] == 64, card["classes"] == 2
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    X_feat = np.array([compute_features(r) for r in train_recs], dtype=np.float32)
    y = np.array([r[0] for r in key_recs], dtype=np.int64)

    # Standardize features
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X = (X_feat - feat_mean) / feat_std

    n, k = X.shape  # k == 8
    C = N_CLASSES
    rng = np.random.default_rng(SEED)

    # Logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # Softmax gradient
            logits = xb @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad = (probs / len(yb)).astype(np.float32)
            # Gradients
            gW = xb.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASSES)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statlin infer: ./infer weights.bin in.rec N
 * Computes 8 statistical features per 64-byte window, standardizes, linear classification. */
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

static void compute_features(const unsigned char *x, float *feat) {
    // x: 64 bytes
    float arr[64];
    for (int i = 0; i < 64; i++) arr[i] = (float)x[i];

    // 1. mean
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += arr[i];
    float mean = sum / 64.0f;
    feat[0] = mean;

    // 2. std
    float sq_sum = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = arr[i] - mean;
        sq_sum += d * d;
    }
    float std = sqrtf(sq_sum / 64.0f);
    feat[1] = std;

    // 3. max, 4. min
    float maxv = arr[0], minv = arr[0];
    for (int i = 1; i < 64; i++) {
        if (arr[i] > maxv) maxv = arr[i];
        if (arr[i] < minv) minv = arr[i];
    }
    feat[2] = maxv;
    feat[3] = minv;

    // 5. max absolute difference
    float max_abs_diff = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = fabsf(arr[i] - arr[i-1]);
        if (d > max_abs_diff) max_abs_diff = d;
    }
    feat[4] = max_abs_diff;

    // 6. zero crossings of first differences
    float d1[63];
    for (int i = 0; i < 63; i++) d1[i] = arr[i+1] - arr[i];
    int zero_cross = 0;
    for (int i = 0; i < 62; i++) {
        if (d1[i] * d1[i+1] < 0.0f) zero_cross++;
    }
    feat[5] = (float)zero_cross;

    // 7. mean difference between first and second half
    float sum_first = 0.0f, sum_second = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += arr[i];
    for (int i = 32; i < 64; i++) sum_second += arr[i];
    feat[6] = sum_first / 32.0f - sum_second / 32.0f;

    // 8. sum of squared second differences
    float sum_sq_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = arr[i+2] - 2.0f * arr[i+1] + arr[i];
        sum_sq_d2 += d2 * d2;
    }
    feat[7] = sum_sq_d2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x53544154) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = (int)hdr[1];
    int n_class = (int)hdr[2];
    if (n_feat != 8 || n_class != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    // Expect: 12 bytes header + 8*4 means + 8*4 stds + 8*2*4 weights + 2*4 biases = 12 + 32 + 32 + 64 + 8 = 148
    if (nw != 148) { fprintf(stderr, "bad weights size %ld\n", nw); return 3; }
    float *feat_mean = (float *)(wb + 12);
    float *feat_std  = feat_mean + 8;
    float *W = feat_std + 8;
    float *b = W + 8 * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // Standardize
        for (int f = 0; f < 8; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }
        // Linear classification
        for (int c = 0; c < 2; c++) {
            float s = b[c];
            for (int f = 0; f < 8; f++) s += feat[f] * W[f * 2 + c];
            scores[c] = s;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```