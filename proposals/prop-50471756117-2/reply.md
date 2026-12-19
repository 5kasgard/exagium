```hypothesis
Family: label-statlinear (linear on 4 handcrafted features).
Why: The anomalies (spike, level shift, frequency change) are global window properties. Mean captures level shift, std captures noise increase, max absolute deviation captures spikes, zero-crossings of first differences captures frequency changes. A 4-feature logistic regression is extremely fast at inference (4 multiplies per class) and should outperform raw-byte linear models that must learn these patterns from 64 weights.
Failure signal: If dev accuracy does not beat label-linear, the raw bytes contain additional discriminative structure not captured by these four statistics, or the linear model on raw bytes learns equivalent features.
```

```python
"""label-statlinear: logistic regression on 4 handcrafted features from 64-byte windows.
Features: mean, std, max|dev|, zero-crossings of first differences.
Train: deterministic Adam on standardized features, hyperparameter search on last 20% of train.in.
Weights format: magic 0x53544C46, nfeat(4), nclass(2), feat_mean[4], feat_std[4], W[4][2], b[2] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 200
SAMPLES = 600000  # not used directly, we use MAX_EPOCHS

# Hyperparameter grid for tuning split (last 20% of train.in)
LR_GRID = [1e-2, 3e-3, 1e-3]
L2_GRID = [1e-4, 1e-3, 1e-5]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 4) float32 features."""
    # Convert to approximate original scale: x = (byte/255)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0
    n = X.shape[0]
    feats = np.zeros((n, 4), dtype=np.float32)
    feats[:, 0] = X.mean(axis=1)                     # mean
    feats[:, 1] = X.std(axis=1)                      # std
    feats[:, 2] = np.abs(X - feats[:, 0:1]).max(axis=1)  # max absolute deviation
    # zero-crossings of first differences
    diff = X[:, 1:] - X[:, :-1]
    signs = np.sign(diff)
    # ignore zeros in sign changes
    zero_cross = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    feats[:, 3] = zero_cross.astype(np.float32)
    return feats

def softmax_grad(logits, y):
    """logits: (batch, C), y: (batch,) int. Returns gradient wrt logits."""
    batch = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y] -= 1.0
    return (probs / batch).astype(np.float32)

def train_logistic(Z, y, C, lr, l2, rng, epochs):
    """Z: (n, k) float32, y: (n,) int64. Returns W (k, C), b (C)."""
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + l2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    n = X_bytes.shape[0]

    # Split: last 20% for tuning
    split = int(n * 0.8)
    X_train, X_val = X_bytes[:split], X_bytes[split:]
    y_train, y_val = y[:split], y[split:]

    # Extract features on full training set to compute standardization stats
    feats_all = extract_features(X_bytes)
    feat_mean = feats_all.mean(axis=0)
    feat_std = feats_all.std(axis=0)
    feat_std[feat_std == 0] = 1.0

    # Standardize
    Z_all = (feats_all - feat_mean) / feat_std
    Z_train, Z_val = Z_all[:split], Z_all[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_W, best_b = None, None
    best_lr, best_l2 = None, None

    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_logistic(Z_train, y_train, C, lr, l2, rng, MAX_EPOCHS)
            logits_val = Z_val @ W + b
            pred_val = logits_val.argmax(axis=1)
            acc = (pred_val == y_val).mean()
            if acc > best_acc:
                best_acc = acc
                best_W, best_b = W.copy(), b.copy()
                best_lr, best_l2 = lr, l2

    # Retrain on all data with best hyperparameters
    W_final, b_final = train_logistic(Z_all, y, C, best_lr, best_l2, rng, MAX_EPOCHS)

    # Write weights.bin
    magic = 0x53544C46  # "STLF"
    nfeat = 4
    out = struct.pack("<3i", magic, nfeat, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += best_W.astype("<f4").tobytes()  # shape (4,2) row-major
    out += best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-statlinear infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x53544C46, nfeat(4), nclass(2), feat_mean[4], feat_std[4], W[4][2], b[2] (float32). */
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
    if (nw < 12 || hd[0] != 0x53544C46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], C = hd[2];
    if (nfeat != 4 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (nfeat + nfeat + nfeat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std  = feat_mean + nfeat;
    const float *W         = feat_std + nfeat;      // [nfeat][C] row-major
    const float *b         = W + nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert bytes to float: (byte/255)*8 - 4
        float sum = 0.0f, sum_sq = 0.0f;
        float max_dev = 0.0f;
        float xvals[64];
        for (int j = 0; j < 64; j++) {
            float val = (xi[j] / 255.0f) * 8.0f - 4.0f;
            xvals[j] = val;
            sum += val;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float dev = xvals[j] - mean;
            sum_sq += dev * dev;
            if (fabsf(dev) > max_dev) max_dev = fabsf(dev);
        }
        float std = sqrtf(sum_sq / 64.0f);
        // zero-crossings of first differences
        int zc = 0;
        float prev_diff = xvals[1] - xvals[0];
        for (int j = 1; j < 63; j++) {
            float diff = xvals[j+1] - xvals[j];
            if (prev_diff * diff < 0.0f) zc++;
            prev_diff = diff;
        }

        // Standardize features
        float feats[4];
        feats[0] = (mean - feat_mean[0]) / feat_std[0];
        feats[1] = (std - feat_mean[1]) / feat_std[1];
        feats[2] = (max_dev - feat_mean[2]) / feat_std[2];
        feats[3] = (zc - feat_mean[3]) / feat_std[3];

        // Compute logits for two classes
        float logits[2] = {b[0], b[1]};
        for (int f = 0; f < 4; f++) {
            logits[0] += feats[f] * W[f * 2 + 0];
            logits[1] += feats[f] * W[f * 2 + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```