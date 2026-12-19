```hypothesis
Family: label-featlin (feature-engineered linear model).  
Why: The anomaly types (spike, level shift, frequency change) manifest as distinct patterns in temporal statistics (differences, autocorrelations, moments). A linear model on 16 handcrafted features captures these more efficiently than 64 raw per-byte features, yielding higher accuracy at similar or lower CPU cost (16 vs 64 dimensions, plus simple O(64) feature extraction).  
Failure signal: Dev accuracy does not exceed label-linear baseline.
```

```python
"""Feature-engineered linear model for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Extracts 16 temporal features per 64-byte window, trains logistic regression with Adam.
Hyperparameters chosen on last 20% of train.in (validation), then retrained on all train."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for validation
L2_GRID = [1e-4, 1e-3, 1e-2]
LR_GRID = [3e-3, 1e-3]
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
VAL_FRACTION = 0.2  # last 20% for validation

MAGIC = 0x46454154  # 'FEAT' little-endian
VERSION = 1
NUM_FEATURES = 16
NUM_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features_np(X):
    """X: (n, 64) uint8 -> (n, 16) float32"""
    n = X.shape[0]
    x = X.astype(np.float32)  # 0..255
    feats = np.zeros((n, NUM_FEATURES), dtype=np.float32)
    for i in range(n):
        xi = x[i]
        # 1 mean
        mean = xi.mean()
        feats[i, 0] = mean
        # 2 std
        diff = xi - mean
        var = (diff * diff).mean()
        std = math.sqrt(var) if var > 0 else 0.0
        feats[i, 1] = std
        # 3 min
        feats[i, 2] = xi.min()
        # 4 max
        feats[i, 3] = xi.max()
        # first differences
        diff1 = xi[1:] - xi[:-1]  # length 63
        # 5 mean diff1
        mean_diff1 = diff1.mean()
        feats[i, 4] = mean_diff1
        # 6 std diff1
        var_diff1 = ((diff1 - mean_diff1) ** 2).mean()
        std_diff1 = math.sqrt(var_diff1) if var_diff1 > 0 else 0.0
        feats[i, 5] = std_diff1
        # 7 max abs diff1
        feats[i, 6] = np.abs(diff1).max()
        # second differences
        diff2 = diff1[1:] - diff1[:-1]  # length 62
        # 8 mean diff2
        mean_diff2 = diff2.mean()
        feats[i, 7] = mean_diff2
        # 9 std diff2
        var_diff2 = ((diff2 - mean_diff2) ** 2).mean()
        std_diff2 = math.sqrt(var_diff2) if var_diff2 > 0 else 0.0
        feats[i, 8] = std_diff2
        # 10 max abs diff2
        feats[i, 9] = np.abs(diff2).max()
        # autocorrelations (using biased estimator for stability)
        if var > 0:
            # 11 lag1
            ac1 = (diff[:-1] * diff[1:]).sum() / (var * 64)
            feats[i, 10] = ac1
            # 12 lag2
            ac2 = (diff[:-2] * diff[2:]).sum() / (var * 64)
            feats[i, 11] = ac2
            # 13 lag4
            ac4 = (diff[:-4] * diff[4:]).sum() / (var * 64)
            feats[i, 12] = ac4
        else:
            feats[i, 10] = feats[i, 11] = feats[i, 12] = 0.0
        # 14 zero-crossing rate of diff1
        zc = ((diff1[:-1] * diff1[1:]) < 0).sum()
        feats[i, 13] = zc / 62.0
        # 15 energy high (mean square of diff1)
        feats[i, 14] = (diff1 * diff1).mean()
        # 16 skewness
        if std > 0:
            feats[i, 15] = (diff ** 3).mean() / (std ** 3)
        else:
            feats[i, 15] = 0.0
    return feats


def train_logreg(F, y, C, lr, l2, epochs, batch, rng):
    n, d = F.shape
    W = np.zeros((C, d), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = F[idx], y[idx]
            # forward
            scores = z @ W.T + b  # (batch, C)
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            # gradient
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)  # (batch, C)
            # gradients for W and b
            gW = z.T @ grad + l2 * W  # (d, C) -> transpose to (C, d)
            gW = gW.T
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def evaluate(F, y, W, b):
    scores = F @ W.T + b
    preds = scores.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    assert n == 4000

    # Extract features
    F = extract_features_np(X_bytes)

    # Validation split (last 20%)
    val_start = int(n * (1 - VAL_FRACTION))
    tr_idx = np.arange(val_start)
    val_idx = np.arange(val_start, n)
    F_tr, y_tr = F[tr_idx], y[tr_idx]
    F_val, y_val = F[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)

    # Grid search
    best_acc = -1.0
    best_lr = LR_GRID[0]
    best_l2 = L2_GRID[0]
    best_W = None
    best_b = None

    for l2 in L2_GRID:
        for lr in LR_GRID:
            W, b = train_logreg(F_tr, y_tr, NUM_CLASSES, lr, l2, MAX_EPOCHS, BATCH, rng)
            acc = evaluate(F_val, y_val, W, b)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_l2 = l2
                best_W = W.copy()
                best_b = b.copy()

    # Retrain on all data with best hyperparameters
    W_final, b_final = train_logreg(F, y, NUM_CLASSES, best_lr, best_l2, MAX_EPOCHS, BATCH, rng)

    # Write weights.bin
    # Format: magic (i32), version (i32), num_features (i32), num_classes (i32),
    #         W (float32[num_classes, num_features]), b (float32[num_classes])
    out = struct.pack("<4i", MAGIC, VERSION, NUM_FEATURES, NUM_CLASSES)
    out += W_final.astype("<f4").tobytes()
    out += b_final.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-engineered linear model inference: ./infer weights.bin in.rec N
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

/* Compute 16 features from 64 bytes (uint8). */
static void extract_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    // 1 mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;
    feat[0] = mean;

    // 2 std
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        var += d * d;
    }
    var /= 64.0f;
    float std = (var > 0.0f) ? sqrtf(var) : 0.0f;
    feat[1] = std;

    // 3 min, 4 max
    float xmin = xf[0], xmax = xf[0];
    for (int i = 1; i < 64; i++) {
        if (xf[i] < xmin) xmin = xf[i];
        if (xf[i] > xmax) xmax = xf[i];
    }
    feat[2] = xmin;
    feat[3] = xmax;

    // first differences
    float diff1[63];
    for (int i = 0; i < 63; i++) diff1[i] = xf[i+1] - xf[i];

    // 5 mean diff1
    float mean_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) mean_diff1 += diff1[i];
    mean_diff1 /= 63.0f;
    feat[4] = mean_diff1;

    // 6 std diff1
    float var_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = diff1[i] - mean_diff1;
        var_diff1 += d * d;
    }
    var_diff1 /= 63.0f;
    float std_diff1 = (var_diff1 > 0.0f) ? sqrtf(var_diff1) : 0.0f;
    feat[5] = std_diff1;

    // 7 max abs diff1
    float max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float a = diff1[i] >= 0 ? diff1[i] : -diff1[i];
        if (a > max_abs_diff1) max_abs_diff1 = a;
    }
    feat[6] = max_abs_diff1;

    // second differences
    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff1[i+1] - diff1[i];

    // 8 mean diff2
    float mean_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) mean_diff2 += diff2[i];
    mean_diff2 /= 62.0f;
    feat[7] = mean_diff2;

    // 9 std diff2
    float var_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = diff2[i] - mean_diff2;
        var_diff2 += d * d;
    }
    var_diff2 /= 62.0f;
    float std_diff2 = (var_diff2 > 0.0f) ? sqrtf(var_diff2) : 0.0f;
    feat[8] = std_diff2;

    // 10 max abs diff2
    float max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float a = diff2[i] >= 0 ? diff2[i] : -diff2[i];
        if (a > max_abs_diff2) max_abs_diff2 = a;
    }
    feat[9] = max_abs_diff2;

    // autocorrelations (biased estimator)
    if (var > 0.0f) {
        // 11 lag1
        float ac1 = 0.0f;
        for (int i = 0; i < 63; i++) ac1 += (xf[i] - mean) * (xf[i+1] - mean);
        ac1 /= (var * 64.0f);
        feat[10] = ac1;
        // 12 lag2
        float ac2 = 0.0f;
        for (int i = 0; i < 62; i++) ac2 += (xf[i] - mean) * (xf[i+2] - mean);
        ac2 /= (var * 64.0f);
        feat[11] = ac2;
        // 13 lag4
        float ac4 = 0.0f;
        for (int i = 0; i < 60; i++) ac4 += (xf[i] - mean) * (xf[i+4] - mean);
        ac4 /= (var * 64.0f);
        feat[12] = ac4;
    } else {
        feat[10] = feat[11] = feat[12] = 0.0f;
    }

    // 14 zero-crossing rate of diff1
    int zc = 0;
    for (int i = 0; i < 62; i++) {
        if (diff1[i] * diff1[i+1] < 0) zc++;
    }
    feat[13] = (float)zc / 62.0f;

    // 15 energy high (mean square of diff1)
    float energy = 0.0f;
    for (int i = 0; i < 63; i++) energy += diff1[i] * diff1[i];
    energy /= 63.0f;
    feat[14] = energy;

    // 16 skewness
    if (std > 0.0f) {
        float skew = 0.0f;
        for (int i = 0; i < 64; i++) {
            float d = xf[i] - mean;
            skew += d * d * d;
        }
        skew /= 64.0f;
        feat[15] = skew / (std * std * std);
    } else {
        feat[15] = 0.0f;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int version = hd[1];
    int d = hd[2];
    int C = hd[3];
    if (version != 1 || d != 16 || C != 2) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expected = 16 + (long)d * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat);
        float scores[2];
        for (int c = 0; c < 2; c++) {
            float sum = b[c];
            for (int j = 0; j < 16; j++) sum += feat[j] * W[(long)c * 16 + j];
            scores[c] = sum;
        }
        out_byte = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```