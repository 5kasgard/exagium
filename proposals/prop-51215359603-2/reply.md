```hypothesis
Family: label-anomfeat (hand-crafted temporal features + logistic regression).
Why: The three anomaly types (spike, level shift, frequency change) produce distinct signatures in mean, variance, derivatives, autocorrelation, and higher-order moments. A small set of 17 interpretable features captures these better than per-byte linear weights, with far fewer parameters (17 vs 64*256) and faster inference.
Failure: If quantization noise overwhelms the statistical signatures, or if the held-back anomalies differ qualitatively from the three known types, the fixed feature set may underfit.
```
```python
"""Anomaly-specific feature extractor + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Features (17): mean, std, range, mean|diff1|, max|diff1|, mean|diff2|, max|diff2|,
zero-crossings(diff1), autocorr@1,2,3, kurtosis, skewness, MAD, P95-P5, energy, diff1_energy, diff2_energy.
Hyperparameters (C in {0.01,0.1,1,10}, LR in {0.1,0.3,1.0}) chosen on last 20% of train.in (tuning split).
Final model trained on all 4000 samples with best hyperparams.
Weights format: magic(0x414E4F46), F=17, float32 mean[F], std[F], w[F], bias."""
import json, math, struct, sys

import numpy as np

SEED = 1
TUNING_FRAC = 0.2
C_GRID = [0.01, 0.1, 1.0, 10.0]
LR_GRID = [0.1, 0.3, 1.0]
MAX_EPOCHS = 200
BATCH = 64
PATIENCE = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) * (8.0 / 255.0) - 4.0)


def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n, d = X_bytes.shape
    assert d == 64
    f = dequantize(X_bytes)  # (n, 64) float32
    feats = np.zeros((n, 17), dtype=np.float32)

    # 0: mean
    feats[:, 0] = f.mean(axis=1)
    # 1: std
    feats[:, 1] = f.std(axis=1)
    # 2: range (max - min)
    feats[:, 2] = f.max(axis=1) - f.min(axis=1)

    # first differences
    diff1 = f[:, 1:] - f[:, :-1]  # (n, 63)
    abs_diff1 = np.abs(diff1)
    # 3: mean|diff1|
    feats[:, 3] = abs_diff1.mean(axis=1)
    # 4: max|diff1|
    feats[:, 4] = abs_diff1.max(axis=1)
    # 7: zero-crossings of diff1 (sign changes)
    sign = np.sign(diff1)
    zc = ((sign[:, 1:] * sign[:, :-1]) < 0).sum(axis=1)
    feats[:, 7] = zc.astype(np.float32)
    # 15: diff1 energy
    feats[:, 15] = (diff1 * diff1).sum(axis=1)

    # second differences
    diff2 = f[:, 2:] - 2 * f[:, 1:-1] + f[:, :-2]  # (n, 62)
    abs_diff2 = np.abs(diff2)
    # 5: mean|diff2|
    feats[:, 5] = abs_diff2.mean(axis=1)
    # 6: max|diff2|
    feats[:, 6] = abs_diff2.max(axis=1)
    # 16: diff2 energy
    feats[:, 16] = (diff2 * diff2).sum(axis=1)

    # autocorrelations at lags 1,2,3
    f_centered = f - f.mean(axis=1, keepdims=True)
    denom = (f_centered * f_centered).sum(axis=1) + 1e-8
    for lag, col in [(1, 8), (2, 9), (3, 10)]:
        num = (f_centered[:, :-lag] * f_centered[:, lag:]).sum(axis=1)
        feats[:, col] = num / denom

    # 11: kurtosis (excess)
    # kurt = E[(x-mu)^4]/sigma^4 - 3
    m4 = ((f_centered ** 4).sum(axis=1) / 64)
    sigma4 = (feats[:, 1] ** 4) + 1e-8
    feats[:, 11] = m4 / sigma4 - 3.0

    # 12: skewness
    m3 = ((f_centered ** 3).sum(axis=1) / 64)
    sigma3 = (feats[:, 1] ** 3) + 1e-8
    feats[:, 12] = m3 / sigma3

    # 13: MAD (median absolute deviation from median)
    for i in range(n):
        row = f[i]
        med = np.median(row)
        feats[i, 13] = np.median(np.abs(row - med))

    # 14: P95 - P5
    for i in range(n):
        row = f[i]
        feats[i, 14] = np.percentile(row, 95) - np.percentile(row, 5)

    # 15,16 already filled

    return feats


def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def train_logreg(X, y, C, lr, max_epochs, batch, patience, rng):
    n, d = X.shape
    w = np.zeros(d, np.float32)
    b = np.float32(0.0)
    best_w, best_b = w.copy(), b
    best_loss = float('inf')
    wait = 0

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            logits = xb @ w + b
            p = sigmoid(logits)
            grad_w = (xb.T @ (p - yb)) / len(yb) + (C * w)  # L2: C * w (since loss has C/2 * ||w||^2)
            grad_b = (p - yb).mean()
            w -= lr * grad_w
            b -= lr * grad_b

        # validation loss on full tuning set (computed outside)
        # We'll just use training loss for early stopping proxy
        logits = X @ w + b
        p = sigmoid(logits)
        loss = -(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)).mean() + 0.5 * C * (w * w).sum()
        if loss < best_loss - 1e-6:
            best_loss = loss
            best_w, best_b = w.copy(), b.copy()
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    return best_w, best_b


def accuracy(X, y, w, b):
    logits = X @ w + b
    pred = (sigmoid(logits) > 0.5).astype(np.int64)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    assert n == 4000

    # Split: last 20% for tuning (800), first 80% for train (3200)
    split = int(n * (1 - TUNING_FRAC))
    X_tr_b, X_va_b = X_bytes[:split], X_bytes[split:]
    y_tr, y_va = y[:split], y[split:]

    # Extract features
    X_tr = extract_features(X_tr_b)
    X_va = extract_features(X_va_b)

    # Standardize on train
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    X_tr_s = (X_tr - mean) / std
    X_va_s = (X_va - mean) / std

    rng = np.random.default_rng(SEED)

    # Grid search
    best_acc = -1.0
    best_w = best_b = None
    best_C = best_lr = None

    for C in C_GRID:
        for lr in LR_GRID:
            w, b = train_logreg(X_tr_s, y_tr, C, lr, MAX_EPOCHS, BATCH, PATIENCE, rng)
            acc = accuracy(X_va_s, y_va, w, b)
            if acc > best_acc:
                best_acc = acc
                best_w, best_b = w.copy(), b
                best_C, best_lr = C, lr

    # Retrain on all data with best hyperparams
    X_all = extract_features(X_bytes)
    X_all_s = (X_all - mean) / std
    rng = np.random.default_rng(SEED)
    w_final, b_final = train_logreg(X_all_s, y, best_C, best_lr, MAX_EPOCHS, BATCH, PATIENCE, rng)

    # Save weights
    # magic, F, mean[F], std[F], w[F], bias
    F = 17
    out = struct.pack("<2i", 0x414E4F46, F)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += best_w.astype("<f4").tobytes()
    out += struct.pack("<f", best_b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Anomaly feature extractor + logistic regression.
 * ./infer weights.bin in.rec N
 * Weights: magic(0x414E4F46), int32 F, float32 mean[F], std[F], w[F], bias.
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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

static float median_of_64(const float *a) {
    float b[64];
    memcpy(b, a, 64 * sizeof(float));
    for (int i = 0; i < 63; i++) {
        for (int j = i + 1; j < 64; j++) {
            if (b[j] < b[i]) { float t = b[i]; b[i] = b[j]; b[j] = t; }
        }
    }
    return 0.5f * (b[31] + b[32]);
}

static float percentile_of_64(const float *a, float p) {
    float b[64];
    memcpy(b, a, 64 * sizeof(float));
    for (int i = 0; i < 63; i++) {
        for (int j = i + 1; j < 64; j++) {
            if (b[j] < b[i]) { float t = b[i]; b[i] = b[j]; b[j] = t; }
        }
    }
    float idx = p / 100.0f * 63.0f;
    int i = (int)idx;
    float f = idx - i;
    if (i >= 63) return b[63];
    return b[i] + f * (b[i + 1] - b[i]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F46) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1];
    if (F != 17) { fprintf(stderr, "bad feature count %d\n", F); return 3; }
    long expected = 8 + 4L * F * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mean = (const float *)(hd + 2);
    const float *std = mean + F;
    const float *w = std + F;
    const float bias = *(const float *)(w + F);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize to float[64]
        float f[64];
        for (int j = 0; j < 64; j++) {
            f[j] = xi[j] * (8.0f / 255.0f) - 4.0f;
        }

        // Compute 17 features
        float feats[17];

        // 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += f[j];
        feats[0] = sum / 64.0f;

        // 1: std, 2: range
        float minv = f[0], maxv = f[0], var = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = f[j] - feats[0];
            var += d * d;
            if (f[j] < minv) minv = f[j];
            if (f[j] > maxv) maxv = f[j];
        }
        feats[1] = sqrtf(var / 64.0f);
        feats[2] = maxv - minv;

        // diff1
        float diff1[63], abs_diff1[63];
        float sum_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f, diff1_energy = 0.0f;
        for (int j = 0; j < 63; j++) {
            diff1[j] = f[j + 1] - f[j];
            abs_diff1[j] = fabsf(diff1[j]);
            sum_abs_diff1 += abs_diff1[j];
            if (abs_diff1[j] > max_abs_diff1) max_abs_diff1 = abs_diff1[j];
            diff1_energy += diff1[j] * diff1[j];
        }
        feats[3] = sum_abs_diff1 / 63.0f;
        feats[4] = max_abs_diff1;
        feats[15] = diff1_energy;

        // zero-crossings of diff1
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            if ((diff1[j] > 0 && diff1[j + 1] < 0) || (diff1[j] < 0 && diff1[j + 1] > 0)) zc++;
        }
        feats[7] = (float)zc;

        // diff2
        float diff2[62], abs_diff2[62];
        float sum_abs_diff2 = 0.0f, max_abs_diff2 = 0.0f, diff2_energy = 0.0f;
        for (int j = 0; j < 62; j++) {
            diff2[j] = f[j + 2] - 2.0f * f[j + 1] + f[j];
            abs_diff2[j] = fabsf(diff2[j]);
            sum_abs_diff2 += abs_diff2[j];
            if (abs_diff2[j] > max_abs_diff2) max_abs_diff2 = abs_diff2[j];
            diff2_energy += diff2[j] * diff2[j];
        }
        feats[5] = sum_abs_diff2 / 62.0f;
        feats[6] = max_abs_diff2;
        feats[16] = diff2_energy;

        // autocorrelations at lags 1,2,3
        float f_centered[64];
        for (int j = 0; j < 64; j++) f_centered[j] = f[j] - feats[0];
        float denom = 0.0f;
        for (int j = 0; j < 64; j++) denom += f_centered[j] * f_centered[j];
        denom += 1e-8f;
        for (int lag = 1; lag <= 3; lag++) {
            float num = 0.0f;
            for (int j = 0; j < 64 - lag; j++) num += f_centered[j] * f_centered[j + lag];
            feats[7 + lag] = num / denom; // 8,9,10
        }

        // kurtosis (excess)
        float m4 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = f_centered[j];
            m4 += d * d * d * d;
        }
        m4 /= 64.0f;
        float sigma4 = feats[1] * feats[1] * feats[1] * feats[1] + 1e-8f;
        feats[11] = m4 / sigma4 - 3.0f;

        // skewness
        float m3 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = f_centered[j];
            m3 += d * d * d;
        }
        m3 /= 64.0f;
        float sigma3 = feats[1] * feats[1] * feats[1] + 1e-8f;
        feats[12] = m3 / sigma3;

        // MAD
        float med = median_of_64(f);
        float abs_dev[64];
        for (int j = 0; j < 64; j++) abs_dev[j] = fabsf(f[j] - med);
        feats[13] = median_of_64(abs_dev);

        // P95 - P5
        feats[14] = percentile_of_64(f, 95.0f) - percentile_of_64(f, 5.0f);

        // Standardize and compute logit
        float logit = bias;
        for (int j = 0; j < 17; j++) {
            float z = (feats[j] - mean[j]) / std[j];
            logit += z * w[j];
        }

        // Sigmoid and threshold
        float p = 1.0f / (1.0f + expf(-logit));
        out_byte = (p > 0.5f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```