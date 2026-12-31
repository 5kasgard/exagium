```hypothesis
Family: anomaly-stats (handcrafted statistical features + logistic regression).
Why: Anomalies (spike, level shift, frequency change) manifest in simple statistics (mean diff, max diff, zero crossings, autocorrelation) that a linear model on raw bytes cannot capture efficiently. A small set of handcrafted features reduces dimensionality and emphasizes relevant temporal patterns, improving accuracy with minimal inference cost (only 12 features).
Failure: If dev accuracy does not exceed label-linear by at least 0.5% (absolute), the feature set is insufficient.
```
```python
"""Anomaly detection via handcrafted statistical features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (12): mean, std, half-mean-diff, max, min, range, mean_abs_diff, max_abs_diff,
zero_crossings, autocorr_lag1, autocorr_lag2, sum_sq_second_diff.
Tunes L2 on last 20% of train, then retrains on all.
Weights file: magic 0x414E4F4D, version 1, num_features (int32),
means[F], stds[F], weights[F], bias (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
BATCH = 64
EPOCHS = 200
L2_CANDIDATES = [0.001, 0.01, 0.1]  # tuned on validation split
NUM_FEATURES = 12
MAGIC = 0x414E4F4D  # 'ANOM'
VERSION = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(samples):
    """samples: 1D uint8 array of length 64. Returns list of 12 floats."""
    x = samples.astype(np.float64)
    # 1. mean
    mean = x.mean()
    # 2. std
    std = x.std()
    # 3. half-mean-diff (first 32 vs last 32)
    half_diff = x[:32].mean() - x[32:].mean()
    # 4. max
    max_val = x.max()
    # 5. min
    min_val = x.min()
    # 6. range
    range_val = max_val - min_val
    # 7. mean absolute first difference
    diff1 = np.abs(np.diff(x))
    mean_abs_diff = diff1.mean()
    # 8. max absolute first difference
    max_abs_diff = diff1.max()
    # 9. zero crossings after subtracting mean
    xc = x - mean
    zero_cross = ((xc[:-1] * xc[1:]) < 0).sum()
    # 10. autocorrelation lag 1
    if std > 0:
        ac1 = np.corrcoef(x[:-1], x[1:])[0, 1]
        ac2 = np.corrcoef(x[:-2], x[2:])[0, 1]
    else:
        ac1 = ac2 = 0.0
    # 11. autocorrelation lag 2
    # (already computed as ac2)
    # 12. sum of squared second differences
    diff2 = x[2:] - 2 * x[1:-1] + x[:-2]
    sum_sq_second_diff = (diff2 ** 2).sum()
    return [mean, std, half_diff, max_val, min_val, range_val,
            mean_abs_diff, max_abs_diff, float(zero_cross), ac1, ac2, sum_sq_second_diff]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logistic_loss(y, p, w, l2):
    # y in {0,1}, p = sigmoid(w·x + b)
    eps = 1e-12
    p = np.clip(p, eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean() + l2 * (w * w).sum()


def train_logistic(X, y, l2, rng, epochs=EPOCHS, batch=BATCH, lr=LR):
    """X: (n, F), y: (n,) in {0,1}. Returns w (F,), b (float)."""
    n, F = X.shape
    w = np.zeros(F, dtype=np.float64)
    b = 0.0
    # Adam state
    m_w, v_w = np.zeros(F), np.zeros(F)
    m_b, v_b = 0.0, 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            Xb, yb = X[idx], y[idx]
            logits = Xb @ w + b
            p = sigmoid(logits)
            grad = (p - yb)[:, None] * Xb  # (batch, F)
            g_w = grad.mean(axis=0) + 2 * l2 * w
            g_b = (p - yb).mean()
            t += 1
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_b = beta1 * m_b + (1 - beta1) * g_b
            v_b = beta2 * v_b + (1 - beta2) * g_b * g_b
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            b -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)
    return w, b


def evaluate(X, y, w, b):
    logits = X @ w + b
    preds = (logits > 0).astype(np.int64)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    # read data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # compute features for all samples
    feats = np.array([compute_features(X_bytes[i]) for i in range(n)], dtype=np.float64)
    # normalization stats on full training set (will be used for final model)
    # but for tuning we split first
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    # shuffle? The card says "file order" for tuning split, so we must NOT shuffle the split.
    # Use last 20% as validation in original order.
    train_idx = idx[:split]
    val_idx = idx[split:]
    X_train, y_train = feats[train_idx], y[train_idx]
    X_val, y_val = feats[val_idx], y[val_idx]
    # normalize using training split stats
    mean_train = X_train.mean(axis=0)
    std_train = X_train.std(axis=0)
    std_train[std_train == 0] = 1.0
    X_train_norm = (X_train - mean_train) / std_train
    X_val_norm = (X_val - mean_train) / std_train
    # tune L2
    best_l2 = L2_CANDIDATES[0]
    best_acc = -1.0
    for l2 in L2_CANDIDATES:
        w, b = train_logistic(X_train_norm, y_train, l2, rng)
        acc = evaluate(X_val_norm, y_val, w, b)
        if acc > best_acc:
            best_acc = acc
            best_l2 = l2
    # retrain on full data with best_l2
    mean_full = feats.mean(axis=0)
    std_full = feats.std(axis=0)
    std_full[std_full == 0] = 1.0
    X_full_norm = (feats - mean_full) / std_full
    w_final, b_final = train_logistic(X_full_norm, y, best_l2, rng)
    # convert to float32 for storage
    mean_full = mean_full.astype(np.float32)
    std_full = std_full.astype(np.float32)
    w_final = w_final.astype(np.float32)
    b_final = np.float32(b_final)
    # write weights file
    out = struct.pack("<3i", MAGIC, VERSION, NUM_FEATURES)
    out += mean_full.tobytes()
    out += std_full.tobytes()
    out += w_final.tobytes()
    out += struct.pack("<f", b_final)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Anomaly detection inference: handcrafted features + logistic regression.
 * ./infer weights.bin in.rec N
 * Reads N records of 64 bytes each, outputs N records of 1 byte (class 0/1). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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

/* Compute 12 features from 64 uint8 samples into float features[12]. */
static void compute_features(const unsigned char *samples, float *features) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)samples[i];

    // 1. mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;

    // 2. std
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; var += d * d; }
    var /= 64.0f;
    float std = sqrtf(var);

    // 3. half-mean-diff
    float mean1 = 0.0f, mean2 = 0.0f;
    for (int i = 0; i < 32; i++) mean1 += x[i];
    for (int i = 32; i < 64; i++) mean2 += x[i];
    mean1 /= 32.0f; mean2 /= 32.0f;
    float half_diff = mean1 - mean2;

    // 4. max, 5. min, 6. range
    float max_val = x[0], min_val = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] > max_val) max_val = x[i];
        if (x[i] < min_val) min_val = x[i];
    }
    float range_val = max_val - min_val;

    // 7. mean_abs_diff, 8. max_abs_diff
    float mean_abs_diff = 0.0f, max_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf(x[i+1] - x[i]);
        mean_abs_diff += d;
        if (d > max_abs_diff) max_abs_diff = d;
    }
    mean_abs_diff /= 63.0f;

    // 9. zero crossings (after subtracting mean)
    int zero_cross = 0;
    for (int i = 0; i < 63; i++) {
        float a = x[i] - mean;
        float b = x[i+1] - mean;
        if (a * b < 0.0f) zero_cross++;
    }

    // 10. autocorr lag1, 11. autocorr lag2
    float ac1 = 0.0f, ac2 = 0.0f;
    if (std > 0.0f) {
        float cov1 = 0.0f, cov2 = 0.0f;
        for (int i = 0; i < 63; i++) cov1 += (x[i] - mean) * (x[i+1] - mean);
        for (int i = 0; i < 62; i++) cov2 += (x[i] - mean) * (x[i+2] - mean);
        ac1 = cov1 / (63.0f * var);
        ac2 = cov2 / (62.0f * var);
    }

    // 12. sum of squared second differences
    float sum_sq_second_diff = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = x[i+2] - 2.0f * x[i+1] + x[i];
        sum_sq_second_diff += d * d;
    }

    features[0] = mean;
    features[1] = std;
    features[2] = half_diff;
    features[3] = max_val;
    features[4] = min_val;
    features[5] = range_val;
    features[6] = mean_abs_diff;
    features[7] = max_abs_diff;
    features[8] = (float)zero_cross;
    features[9] = ac1;
    features[10] = ac2;
    features[11] = sum_sq_second_diff;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights (too small)\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x414E4F4D || hd[1] != 1) { fprintf(stderr, "bad weights magic/version\n"); return 3; }
    int F = hd[2];
    if (F != 12) { fprintf(stderr, "bad weights: expected 12 features, got %d\n", F); return 3; }
    long expected = 16 + 12L * F;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    float *means = (float *)(wbuf + 16);
    float *stds = means + F;
    float *weights = stds + F;
    float bias = *(float *)(weights + F);

    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;
    float features[12], norm_features[12];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, features);
        for (int j = 0; j < F; j++) {
            float std = stds[j];
            norm_features[j] = (features[j] - means[j]) / (std != 0.0f ? std : 1.0f);
        }
        float score = bias;
        for (int j = 0; j < F; j++) score += norm_features[j] * weights[j];
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```