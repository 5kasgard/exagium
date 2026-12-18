```hypothesis
Family: label-anomfeat (handcrafted features + logistic regression).
Why: The anomalies (spike, level shift, frequency change) are global temporal patterns that per-byte linear models miss. Ten cheap statistics (mean, std, min, max, half-window means, mean difference, max abs deviation, zero-crossings, lag-1 autocorrelation) capture these patterns. A linear classifier on these features should be more accurate and much faster (only 10 features vs 64*256 table lookups).
Failure signal: If dev accuracy ≤ label-linear (≈0.95) or instructions/item ≥ label-linear, the features are insufficient or overhead too high.
```

```python
"""label-anomfeat: handcrafted features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x414E4F4D, int32 F, int32 C, float32 feature_means[F], float32 feature_stds[F],
float32 weights[C][F] (row-major), float32 bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.1
L2 = 1e-4
BATCH = 64
EPOCHS = 200
VAL_FRACTION = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feats = np.zeros((n, 10), dtype=np.float64)
    for i in range(n):
        x = X[i].astype(np.float64)
        mean = x.mean()
        diff = x - mean
        std = diff.std()
        feats[i, 0] = mean
        feats[i, 1] = std
        feats[i, 2] = x.max()
        feats[i, 3] = x.min()
        feats[i, 4] = x[:32].mean()
        feats[i, 5] = x[32:].mean()
        feats[i, 6] = feats[i, 4] - feats[i, 5]
        feats[i, 7] = np.abs(diff).max()
        feats[i, 8] = np.sum(diff[:-1] * diff[1:] < 0)
        denom = np.sum(diff[:-1] ** 2)
        feats[i, 9] = np.sum(diff[:-1] * diff[1:]) / denom if denom > 0 else 0.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Compute features
    F = 10
    feats = compute_features(X)

    # Split for validation (last 20%)
    val_size = int(n * VAL_FRACTION)
    train_feats, val_feats = feats[:-val_size], feats[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    # Standardize on training set
    f_means = train_feats.mean(axis=0)
    f_stds = train_feats.std(axis=0)
    f_stds[f_stds == 0] = 1.0
    train_feats = (train_feats - f_means) / f_stds
    val_feats = (val_feats - f_means) / f_stds

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, (C, F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    def softmax_grad(logits, y_idx):
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)

    best_val_acc = -1.0
    best_W, best_b = W.copy(), b.copy()

    for epoch in range(EPOCHS):
        order = rng.permutation(len(train_feats))
        for s in range(0, len(train_feats), BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = train_feats[idx], train_y[idx]
            logits = Xb @ W.T + b
            g = softmax_grad(logits, yb)  # (batch, C)
            grad_W = g.T @ Xb + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            # Adam update
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            mb = 0.9 * mb + 0.1 * grad_b
            vb = 0.999 * vb + 0.001 * grad_b * grad_b
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)

        # Validation accuracy
        val_logits = val_feats @ W.T + b
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == val_y).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_W, best_b = W.copy(), b.copy()

    # Retrain on full data with best hyperparameters? We just keep the best weights from validation.
    # But we must train on all data per card. So we do one more pass on full data starting from best weights.
    W, b = best_W, best_b
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    full_feats = (feats - f_means) / f_stds
    for epoch in range(50):  # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = full_feats[idx], y[idx]
            logits = Xb @ W.T + b
            g = softmax_grad(logits, yb)
            grad_W = g.T @ Xb + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            mb = 0.9 * mb + 0.1 * grad_b
            vb = 0.999 * vb + 0.001 * grad_b * grad_b
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)

    # Save weights
    magic = 0x414E4F4D  # 'ANOM'
    expected_size = 4 + 4 + 4 + 4*F + 4*F + 4*C*F + 4*C
    out = struct.pack("<3i", magic, F, C)
    out += f_means.astype("<f4").tobytes()
    out += f_stds.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()  # row-major C x F
    out += b.astype("<f4").tobytes()
    assert len(out) == expected_size
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Computes 10 features per 64-byte window, standardizes, linear classification. */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t F = *(int32_t*)(wb+4);
    int32_t C = *(int32_t*)(wb+8);
    if (F != 10 || C != 2) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 12 + 4L*F + 4L*F + 4L*C*F + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_means = (const float*)(wb + 12);
    const float *f_stds  = f_means + F;
    const float *weights = f_stds + F;          // C x F row-major
    const float *bias    = weights + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double feat[10];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute features
        double sum = 0.0;
        for (int j = 0; j < 64; j++) sum += xi[j];
        double mean = sum / 64.0;

        double var = 0.0;
        double max_val = xi[0], min_val = xi[0];
        double sum_first = 0.0, sum_second = 0.0;
        double max_abs_dev = 0.0;
        int zero_cross = 0;
        double prev_diff = xi[0] - mean;
        double autocorr_num = 0.0, autocorr_den = 0.0;

        for (int j = 0; j < 64; j++) {
            double diff = xi[j] - mean;
            var += diff * diff;
            if (xi[j] > max_val) max_val = xi[j];
            if (xi[j] < min_val) min_val = xi[j];
            if (j < 32) sum_first += xi[j]; else sum_second += xi[j];
            double abs_dev = fabs(diff);
            if (abs_dev > max_abs_dev) max_abs_dev = abs_dev;
            if (j > 0) {
                if (prev_diff * diff < 0) zero_cross++;
                autocorr_num += prev_diff * diff;
                autocorr_den += prev_diff * prev_diff;
            }
            prev_diff = diff;
        }
        double std = sqrt(var / 64.0);
        double mean_first = sum_first / 32.0;
        double mean_second = sum_second / 32.0;
        double diff_means = mean_first - mean_second;
        double autocorr = (autocorr_den > 0) ? autocorr_num / autocorr_den : 0.0;

        feat[0] = mean;
        feat[1] = std;
        feat[2] = max_val;
        feat[3] = min_val;
        feat[4] = mean_first;
        feat[5] = mean_second;
        feat[6] = diff_means;
        feat[7] = max_abs_dev;
        feat[8] = (double)zero_cross;
        feat[9] = autocorr;

        // Standardize and compute scores
        for (int c = 0; c < C; c++) {
            scores[c] = bias[c];
            for (int f = 0; f < F; f++) {
                double standardized = (feat[f] - f_means[f]) / f_stds[f];
                scores[c] += standardized * weights[c * F + f];
            }
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```