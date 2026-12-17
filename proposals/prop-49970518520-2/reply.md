```hypothesis
Family: label-temporal. Anomalies (spike, level shift, frequency change) in 64-sample quantized sinusoids are temporal patterns poorly captured by per-byte linear models. A fixed set of 10 handcrafted time-series features (mean, std, range, first/second difference statistics, autocorrelation at lags 1-2, DFT magnitudes at 2 frequencies) feeds a tiny linear classifier. This adds minimal CPU cost (O(64) feature extraction + 10x2 dot product) while modeling temporal structure. If dev accuracy does not exceed label-linear, the feature set is insufficient for these anomaly types.
```
```python
"""label-temporal: handcrafted temporal features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
VAL_FRACTION = 0.2  # last 20% for tuning split

MAGIC = 0x54454D31  # 'TEM1'
NUM_FEATURES = 10
NUM_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    """Convert 64 uint8 bytes to float32 in [-4, 4]."""
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 10) float32 features."""
    n = X_bytes.shape[0]
    X = dequantize(X_bytes)  # (n, 64)
    feats = np.zeros((n, NUM_FEATURES), dtype=np.float32)

    # 0: mean
    feats[:, 0] = X.mean(axis=1)
    # 1: std
    feats[:, 1] = X.std(axis=1)
    # 2: range (max - min)
    feats[:, 2] = X.max(axis=1) - X.min(axis=1)

    # first differences
    diff1 = X[:, 1:] - X[:, :-1]  # (n, 63)
    abs_diff1 = np.abs(diff1)
    # 3: mean absolute first difference
    feats[:, 3] = abs_diff1.mean(axis=1)
    # 4: max absolute first difference
    feats[:, 4] = abs_diff1.max(axis=1)

    # second differences
    diff2 = diff1[:, 1:] - diff1[:, :-1]  # (n, 62)
    abs_diff2 = np.abs(diff2)
    # 5: mean absolute second difference
    feats[:, 5] = abs_diff2.mean(axis=1)

    # autocorrelation at lag 1 and 2 (using dequantized signal)
    # normalize by variance (with epsilon)
    var = X.var(axis=1) + 1e-8
    # lag 1
    ac1 = (X[:, :-1] * X[:, 1:]).mean(axis=1) / var
    feats[:, 6] = ac1
    # lag 2
    ac2 = (X[:, :-2] * X[:, 2:]).mean(axis=1) / var
    feats[:, 7] = ac2

    # DFT magnitudes at k=1 and k=2 (64-point DFT, real signal)
    # Precompute cosine/sine weights for k=1,2
    n_samples = 64
    k_vals = [1, 2]
    for idx, k in enumerate(k_vals):
        angles = 2.0 * np.pi * k * np.arange(n_samples) / n_samples
        cos_w = np.cos(angles).astype(np.float32)
        sin_w = np.sin(angles).astype(np.float32)
        real = (X * cos_w).sum(axis=1)
        imag = (X * sin_w).sum(axis=1)
        mag = np.sqrt(real * real + imag * imag)
        feats[:, 8 + idx] = mag

    return feats


def softmax_grad(logits, y):
    """logits: (batch, C), y: (batch,) int. Returns gradient (batch, C)."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def train_linear(Z, y, C, rng, epochs, batch, lr, l2):
    """Z: (n, F) float32, y: (n,) int64. Returns W (F, C), b (C)."""
    n, F = Z.shape
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)  # (batch, C)
            grad_W = z.T @ g + l2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: first 80% train_part, last 20% val_part (tuning split)
    split = int(n * (1 - VAL_FRACTION))
    X_train_part, X_val_part = X_bytes[:split], X_bytes[split:]
    y_train_part, y_val_part = y[:split], y[split:]

    # Extract features on both parts
    feats_train_part = extract_features(X_train_part)
    feats_val_part = extract_features(X_val_part)

    # Normalize using train_part statistics
    feat_mean = feats_train_part.mean(axis=0)
    feat_std = feats_train_part.std(axis=0)
    feat_std[feat_std == 0] = 1.0

    Z_train_part = (feats_train_part - feat_mean) / feat_std
    Z_val_part = (feats_val_part - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))

    # Train on train_part (for validation monitoring, not required but kept for structure)
    W_val, b_val = train_linear(Z_train_part, y_train_part, 2, rng, epochs, BATCH, LR, L2)

    # Now retrain on ALL data as per contract
    feats_all = extract_features(X_bytes)
    feat_mean_all = feats_all.mean(axis=0)
    feat_std_all = feats_all.std(axis=0)
    feat_std_all[feat_std_all == 0] = 1.0
    Z_all = (feats_all - feat_mean_all) / feat_std_all

    rng = np.random.default_rng(SEED)  # reset seed for determinism
    epochs_all = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_final, b_final = train_linear(Z_all, y, 2, rng, epochs_all, BATCH, LR, L2)

    # Write weights.bin
    # Format: magic (i32), F (i32), C (i32), feat_mean[F] (f32), feat_std[F] (f32), W[F*C] (f32), b[C] (f32)
    out = struct.pack("<3i", MAGIC, NUM_FEATURES, NUM_CLASSES)
    out += feat_mean_all.astype("<f4").tobytes()
    out += feat_std_all.astype("<f4").tobytes()
    out += W_final.astype("<f4").tobytes()
    out += b_final.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-temporal inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic(0x54454D31), F, C, mean[F], std[F], W[F*C], b[C] (all float32 LE). */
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

/* Dequantize one byte to float in [-4, 4] */
static inline float dequant(unsigned char b) {
    return (b / 255.0f) * 8.0f - 4.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 12 || hdr[0] != 0x54454D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hdr[1], C = hdr[2];
    if (F != 10 || C != 2) { fprintf(stderr, "unexpected F=%d C=%d\n", F, C); return 3; }
    size_t expected = 12 + (size_t)F * 4 * 2 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hdr + 3);
    const float *std = mean + F;
    const float *W = std + F;
    const float *b = W + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Precompute DFT weights for k=1,2 (64 samples) */
    float cos1[64], sin1[64], cos2[64], sin2[64];
    for (int n = 0; n < 64; n++) {
        float a = 2.0f * M_PI * n / 64.0f;
        cos1[n] = cosf(a); sin1[n] = sinf(a);
        cos2[n] = cosf(2.0f * a); sin2[n] = sinf(2.0f * a);
    }

    float feat[10], z[10], scores[2];
    unsigned char rec_bytes[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memcpy(rec_bytes, xi, 64);

        /* Compute 10 features */
        float sum = 0, sum_sq = 0, maxv = -1e9, minv = 1e9;
        float diff1_abs_sum = 0, diff1_abs_max = 0;
        float diff2_abs_sum = 0;
        float ac1_num = 0, ac2_num = 0;
        float real1 = 0, imag1 = 0, real2 = 0, imag2 = 0;
        float prev = 0, prev2 = 0;
        float x_f[64];

        for (int n = 0; n < 64; n++) {
            float val = dequant(rec_bytes[n]);
            x_f[n] = val;
            sum += val;
            sum_sq += val * val;
            if (val > maxv) maxv = val;
            if (val < minv) minv = val;

            real1 += val * cos1[n];
            imag1 += val * sin1[n];
            real2 += val * cos2[n];
            imag2 += val * sin2[n];
        }
        float mean_val = sum / 64.0f;
        float var = sum_sq / 64.0f - mean_val * mean_val;
        if (var < 0) var = 0;
        float std_val = sqrtf(var + 1e-8f);

        feat[0] = mean_val;
        feat[1] = std_val;
        feat[2] = maxv - minv;

        /* Differences and autocorrelations */
        for (int n = 1; n < 64; n++) {
            float d1 = x_f[n] - x_f[n-1];
            float ad1 = fabsf(d1);
            diff1_abs_sum += ad1;
            if (ad1 > diff1_abs_max) diff1_abs_max = ad1;
            if (n >= 2) {
                float d2 = x_f[n] - 2*x_f[n-1] + x_f[n-2];
                diff2_abs_sum += fabsf(d2);
            }
        }
        feat[3] = diff1_abs_sum / 63.0f;
        feat[4] = diff1_abs_max;
        feat[5] = diff2_abs_sum / 62.0f;

        for (int n = 0; n < 63; n++) ac1_num += x_f[n] * x_f[n+1];
        for (int n = 0; n < 62; n++) ac2_num += x_f[n] * x_f[n+2];
        feat[6] = ac1_num / (63.0f * (var + 1e-8f));
        feat[7] = ac2_num / (62.0f * (var + 1e-8f));

        feat[8] = sqrtf(real1*real1 + imag1*imag1);
        feat[9] = sqrtf(real2*real2 + imag2*imag2);

        /* Normalize */
        for (int f = 0; f < 10; f++) {
            z[f] = (feat[f] - mean[f]) / std[f];
        }

        /* Linear scores */
        scores[0] = b[0];
        scores[1] = b[1];
        for (int f = 0; f < 10; f++) {
            scores[0] += z[f] * W[f * 2 + 0];
            scores[1] += z[f] * W[f * 2 + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```