```hypothesis
Family: label-statfeat (statistical features + logistic regression).
Why: The anomaly types (spike, level shift, frequency change) in 64-sample sinusoids manifest clearly in simple statistics: mean/std per half-window capture level shifts; max/mean absolute first/second differences capture spikes and frequency changes. A linear model on these 12 features should separate classes better than raw per-byte linear model, with far fewer parameters (12*2 weights) and faster inference.
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5 percentage points, the feature set is insufficient for this task.
```

```python
"""label-statfeat: statistical features + logistic regression for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (12): mean, std, min, max, max|diff1|, mean|diff1|, max|diff2|, mean|diff2|,
               mean_first_half, mean_second_half, std_first_half, std_second_half.
Hyperparameters chosen on last 20% tuning split, then trained on all 4000 samples.
Weights format: magic 0x54414546 ('FEAT'), int32 d, F, C; float32 means[F], stds[F], weights[C][F], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
LR_GRID = [1e-2, 3e-3, 1e-3]
L2_GRID = [1e-4, 1e-3, 0.0]
BATCH = 64
TUNE_EPOCHS = 50
FINAL_EPOCHS = 100
SAMPLES_PER_EPOCH = 600000  # not used directly, we use fixed epochs
F = 12  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    """X: (n, 64) uint8 -> (n, F) float32"""
    n, d = X.shape
    assert d == 64
    xf = X.astype(np.float32)
    feats = np.zeros((n, F), dtype=np.float32)
    # 0: mean
    feats[:, 0] = xf.mean(axis=1)
    # 1: std
    feats[:, 1] = xf.std(axis=1)
    # 2: min
    feats[:, 2] = xf.min(axis=1)
    # 3: max
    feats[:, 3] = xf.max(axis=1)
    # first differences
    diff1 = xf[:, 1:] - xf[:, :-1]          # (n, 63)
    abs_diff1 = np.abs(diff1)
    # 4: max |diff1|
    feats[:, 4] = abs_diff1.max(axis=1)
    # 5: mean |diff1|
    feats[:, 5] = abs_diff1.mean(axis=1)
    # second differences
    diff2 = xf[:, 2:] - 2*xf[:, 1:-1] + xf[:, :-2]  # (n, 62)
    abs_diff2 = np.abs(diff2)
    # 6: max |diff2|
    feats[:, 6] = abs_diff2.max(axis=1)
    # 7: mean |diff2|
    feats[:, 7] = abs_diff2.mean(axis=1)
    # half-window stats
    first = xf[:, :32]
    second = xf[:, 32:]
    # 8: mean first half
    feats[:, 8] = first.mean(axis=1)
    # 9: mean second half
    feats[:, 9] = second.mean(axis=1)
    # 10: std first half
    feats[:, 10] = first.std(axis=1)
    # 11: std second half
    feats[:, 11] = second.std(axis=1)
    return feats

def softmax_grad(logits, y):
    """logits: (batch, C), y: (batch,) int. Returns gradient of cross-entropy wrt logits."""
    batch = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y] -= 1.0
    return probs / batch

def train_logreg(Z, y, C, lr, l2, epochs, batch_size, rng, init_scale=1.0):
    """Train linear softmax classifier with Adam. Returns (W, b)."""
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * init_scale * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + l2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b

def evaluate(Z, y, W, b):
    logits = Z @ W + b
    preds = np.argmax(logits, axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64, "This family expects 64-byte input"
    n = X.shape[0]
    assert n == 4000, "Training set must be 4000 samples"

    # Extract features for all data
    feats = extract_features(X)  # (4000, 12)

    # Split: last 20% for tuning
    tune_size = n // 5  # 800
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    Z_train = feats[train_idx]
    y_train = y[train_idx]
    Z_tune = feats[tune_idx]
    y_tune = y[tune_idx]

    # Standardize using training split statistics
    mean = Z_train.mean(axis=0)
    std = Z_train.std(axis=0)
    std[std == 0] = 1.0
    Z_train_std = (Z_train - mean) / std
    Z_tune_std = (Z_tune - mean) / std

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_lr = LR_GRID[0]
    best_l2 = L2_GRID[0]
    best_W = None
    best_b = None

    # Grid search on tuning split
    for lr in LR_GRID:
        for l2 in L2_GRID:
            # Use a deterministic sub-seed for each combo
            sub_rng = np.random.default_rng(SEED + int(lr*1e6) + int(l2*1e6))
            W, b = train_logreg(Z_train_std, y_train, C, lr, l2, TUNE_EPOCHS, BATCH, sub_rng)
            acc = evaluate(Z_tune_std, y_tune, W, b)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_l2 = l2
                best_W = W.copy()
                best_b = b.copy()

    # Retrain on all data with best hyperparameters
    # Recompute mean/std on all data
    mean_all = feats.mean(axis=0)
    std_all = feats.std(axis=0)
    std_all[std_all == 0] = 1.0
    Z_all_std = (feats - mean_all) / std_all
    final_rng = np.random.default_rng(SEED + 12345)  # fixed seed for final training
    W_final, b_final = train_logreg(Z_all_std, y, C, best_lr, best_l2, FINAL_EPOCHS, BATCH, final_rng)

    # Write weights.bin
    # Magic 0x54414546 ('FEAT' little-endian), d, F, C
    header = struct.pack("<4i", 0x54414546, d, F, C)
    # means[F], stds[F] as float32
    means_bytes = mean_all.astype("<f4").tobytes()
    stds_bytes = std_all.astype("<f4").tobytes()
    # weights[C][F] row-major (class 0 then class 1)
    weights_bytes = W_final.T.astype("<f4").tobytes()  # W_final is (F, C), transpose to (C, F)
    bias_bytes = b_final.astype("<f4").tobytes()
    out = header + means_bytes + stds_bytes + weights_bytes + bias_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-statfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1).
 * Weights format: magic 0x54414546, int32 d, F, C; float32 means[F], stds[F], weights[C][F], bias[C]. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54414546) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 12 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * (2*F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *means = (const float *)(hd + 4);
    const float *stds = means + F;
    const float *weights = stds + F;           // [C][F] row-major
    const float *bias = weights + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float features[12];
    float standardized[12];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Compute features (identical to Python)
        float sum = 0.0f, sum_sq = 0.0f;
        float min_val = 255.0f, max_val = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            sum += v;
            sum_sq += v * v;
            if (v < min_val) min_val = v;
            if (v > max_val) max_val = v;
        }
        float mean = sum / d;
        float variance = sum_sq / d - mean * mean;
        float std = (variance > 0.0f) ? sqrtf(variance) : 1.0f;

        features[0] = mean;
        features[1] = std;
        features[2] = min_val;
        features[3] = max_val;

        // first differences
        float max_abs_diff1 = 0.0f, sum_abs_diff1 = 0.0f;
        for (int j = 1; j < d; j++) {
            float diff = (float)xi[j] - (float)xi[j-1];
            float ad = fabsf(diff);
            if (ad > max_abs_diff1) max_abs_diff1 = ad;
            sum_abs_diff1 += ad;
        }
        features[4] = max_abs_diff1;
        features[5] = sum_abs_diff1 / (d - 1);

        // second differences
        float max_abs_diff2 = 0.0f, sum_abs_diff2 = 0.0f;
        for (int j = 2; j < d; j++) {
            float diff2 = (float)xi[j] - 2.0f*(float)xi[j-1] + (float)xi[j-2];
            float ad = fabsf(diff2);
            if (ad > max_abs_diff2) max_abs_diff2 = ad;
            sum_abs_diff2 += ad;
        }
        features[6] = max_abs_diff2;
        features[7] = sum_abs_diff2 / (d - 2);

        // half-window stats
        float sum_first = 0.0f, sum_sq_first = 0.0f;
        float sum_second = 0.0f, sum_sq_second = 0.0f;
        for (int j = 0; j < 32; j++) {
            float v = (float)xi[j];
            sum_first += v;
            sum_sq_first += v * v;
        }
        for (int j = 32; j < 64; j++) {
            float v = (float)xi[j];
            sum_second += v;
            sum_sq_second += v * v;
        }
        float mean_first = sum_first / 32.0f;
        float var_first = sum_sq_first / 32.0f - mean_first * mean_first;
        float mean_second = sum_second / 32.0f;
        float var_second = sum_sq_second / 32.0f - mean_second * mean_second;

        features[8] = mean_first;
        features[9] = mean_second;
        features[10] = (var_first > 0.0f) ? sqrtf(var_first) : 1.0f;
        features[11] = (var_second > 0.0f) ? sqrtf(var_second) : 1.0f;

        // Standardize
        for (int f = 0; f < F; f++) {
            float s = stds[f];
            standardized[f] = (features[f] - means[f]) / (s != 0.0f ? s : 1.0f);
        }

        // Compute scores
        for (int c = 0; c < C; c++) {
            float score = bias[c];
            const float *w = weights + c * F;
            for (int f = 0; f < F; f++) {
                score += standardized[f] * w[f];
            }
            scores[c] = score;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```