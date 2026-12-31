```hypothesis
The anomaly detection task involves temporal patterns (spikes, level shifts, frequency changes) that a linear per-position model cannot capture well. A small 1D CNN with multiple kernel sizes (3,5,7) can learn local temporal features and achieve higher accuracy with minimal computational overhead. The model uses per-position normalization, 24 convolutional filters (8 per kernel size), global average pooling, and a linear classifier. If dev accuracy does not exceed label-linear by at least 0.5%, the approach is not justified for this task.
```

```python
"""1D CNN family for anomaly detection on 64-byte windows.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: per-position z-score -> 1D conv (kernel 3,5,7, 8 filters each) -> ReLU -> global avg pool -> linear (2 classes).
Trains on first 80% of train.in, validates on last 20%, then retrains on all data for the best epoch.
Weights format: magic 0x434E4E31, d, num_filters; then float32 arrays: mean[d], std[d], conv_w[total_k], conv_b[F], lin_w[F*2], lin_b[2]."""
import json, math, struct, sys

import numpy as np

# Fixed architecture
KERNEL_SIZES = [3, 5, 7]
FILTERS_PER_SIZE = [8, 8, 8]
NUM_FILTERS = sum(FILTERS_PER_SIZE)  # 24
TOTAL_CONV_WEIGHTS = sum(f * k for f, k in zip(FILTERS_PER_SIZE, KERNEL_SIZES))  # 120
NUM_CLASSES = 2
SEED = 1
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 50
L2 = 1e-5
EPS = 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_patches(X, k):
    """X: (n, d) -> patches: (n, d-k+1, k)"""
    n, d = X.shape
    L = d - k + 1
    strides = X.strides
    return np.lib.stride_tricks.as_strided(X, shape=(n, L, k), strides=(strides[0], strides[1], strides[1]))

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_total = X_bytes.shape[0]
    assert n_total == 4000

    # Split: last 20% for tuning
    n_tune = n_total // 5  # 800
    n_train = n_total - n_tune  # 3200
    X_train_bytes, X_tune_bytes = X_bytes[:n_train], X_bytes[n_train:]
    y_train, y_tune = y[:n_train], y[n_train:]

    rng = np.random.default_rng(SEED)

    # Compute per-position mean/std on training portion
    X_train_f = X_train_bytes.astype(np.float32)
    mean = X_train_f.mean(axis=0)
    std = X_train_f.std(axis=0)
    std[std < EPS] = 1.0

    def normalize(X_bytes):
        Xf = X_bytes.astype(np.float32)
        return (Xf - mean) / std

    X_train = normalize(X_train_bytes)
    X_tune = normalize(X_tune_bytes)

    # Initialize parameters
    params = []
    param_shapes = []
    # Conv weights and biases
    for k, f in zip(KERNEL_SIZES, FILTERS_PER_SIZE):
        # He initialization for ReLU
        scale = math.sqrt(2.0 / k)
        for _ in range(f):
            w = (rng.normal(0, scale, size=k)).astype(np.float32)
            b = np.zeros((), dtype=np.float32)
            params.append(w)
            param_shapes.append(('conv_w', k))
            params.append(b)
            param_shapes.append(('conv_b',))
    # Linear weights and biases
    W_lin = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), size=(NUM_FILTERS, NUM_CLASSES))).astype(np.float32)
    b_lin = np.zeros(NUM_CLASSES, dtype=np.float32)
    params.append(W_lin)
    param_shapes.append(('lin_w', NUM_FILTERS, NUM_CLASSES))
    params.append(b_lin)
    param_shapes.append(('lin_b', NUM_CLASSES))

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch, training=True):
        """Returns features (n, F), and cache for backward if training."""
        n = X_batch.shape[0]
        # Convolution + ReLU + GlobalAvgPool for each filter
        features = np.zeros((n, NUM_FILTERS), dtype=np.float32)
        cache = [] if training else None
        param_idx = 0
        for k, f in zip(KERNEL_SIZES, FILTERS_PER_SIZE):
            L = d - k + 1
            patches = extract_patches(X_batch, k)  # (n, L, k)
            for _ in range(f):
                w = params[param_idx]; b = params[param_idx + 1]
                param_idx += 2
                conv_out = np.einsum('nlk,k->nl', patches, w) + b  # (n, L)
                relu_out = np.maximum(conv_out, 0)
                pool_out = relu_out.mean(axis=1)  # (n,)
                features[:, param_idx // 2 - 1] = pool_out
                if training:
                    cache.append((patches, conv_out, relu_out, w))
        # Linear
        scores = features @ params[-2] + params[-1]  # (n, 2)
        if training:
            cache.append((features,))
        return scores, cache

    def loss_and_grad(scores, y_batch, cache):
        n = scores.shape[0]
        # Softmax cross-entropy
        max_s = scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        probs[np.arange(n), y_batch] -= 1.0
        d_scores = probs / n  # (n, 2)

        # Linear gradients
        features = cache[-1][0]
        d_W_lin = features.T @ d_scores
        d_b_lin = d_scores.sum(axis=0)
        d_features = d_scores @ params[-2].T  # (n, F)

        # Conv gradients
        grads = [None] * len(params)
        grads[-2] = d_W_lin + L2 * params[-2]
        grads[-1] = d_b_lin

        param_idx = 0
        cache_idx = 0
        for k, f in zip(KERNEL_SIZES, FILTERS_PER_SIZE):
            L = d - k + 1
            for _ in range(f):
                patches, conv_out, relu_out, w = cache[cache_idx]
                cache_idx += 1
                d_pool = d_features[:, param_idx // 2]  # (n,)
                d_relu = (d_pool[:, None] / L) * (conv_out > 0)  # (n, L)
                d_w = np.einsum('nlk,nl->k', patches, d_relu)
                d_b = d_relu.sum()
                grads[param_idx] = d_w + L2 * w
                grads[param_idx + 1] = d_b
                # We don't need d_X for further layers (no more conv layers)
                param_idx += 2
        return grads

    def evaluate(X, y):
        scores, _ = forward(X, training=False)
        preds = scores.argmax(axis=1)
        return (preds == y).mean()

    # Training on train portion
    best_acc = -1.0
    best_epoch = 0
    best_params = None
    indices = np.arange(n_train)

    for epoch in range(1, MAX_EPOCHS + 1):
        # Shuffle
        rng.shuffle(indices)
        for start in range(0, n_train, BATCH):
            idx = indices[start:start + BATCH]
            X_batch = X_train[idx]
            y_batch = y_train[idx]
            scores, cache = forward(X_batch)
            grads = loss_and_grad(scores, y_batch, cache)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Evaluate on tune
        acc = evaluate(X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        # Early stop if no improvement for 10 epochs? Not needed.

    print(f"Best tune epoch: {best_epoch}, acc: {best_acc:.4f}", file=sys.stderr)

    # Retrain on full data for best_epoch epochs
    # Re-initialize with same seed to ensure determinism
    rng = np.random.default_rng(SEED)
    params = []
    for k, f in zip(KERNEL_SIZES, FILTERS_PER_SIZE):
        scale = math.sqrt(2.0 / k)
        for _ in range(f):
            w = (rng.normal(0, scale, size=k)).astype(np.float32)
            b = np.zeros((), dtype=np.float32)
            params.append(w)
            params.append(b)
    W_lin = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), size=(NUM_FILTERS, NUM_CLASSES))).astype(np.float32)
    b_lin = np.zeros(NUM_CLASSES, dtype=np.float32)
    params.append(W_lin)
    params.append(b_lin)

    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Recompute mean/std on full training data
    X_full_f = X_bytes.astype(np.float32)
    mean_full = X_full_f.mean(axis=0)
    std_full = X_full_f.std(axis=0)
    std_full[std_full < EPS] = 1.0

    def normalize_full(X_bytes):
        return (X_bytes.astype(np.float32) - mean_full) / std_full

    X_full = normalize_full(X_bytes)
    indices_full = np.arange(n_total)

    for epoch in range(1, best_epoch + 1):
        rng.shuffle(indices_full)
        for start in range(0, n_total, BATCH):
            idx = indices_full[start:start + BATCH]
            X_batch = X_full[idx]
            y_batch = y[idx]
            scores, cache = forward(X_batch)
            grads = loss_and_grad(scores, y_batch, cache)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # magic, d, num_filters
    out = struct.pack("<3i", 0x434E4E31, d, NUM_FILTERS)
    # mean, std
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    # conv weights and biases (in order of filters)
    param_idx = 0
    for k, f in zip(KERNEL_SIZES, FILTERS_PER_SIZE):
        for _ in range(f):
            out += params[param_idx].astype("<f4").tobytes()  # w
            param_idx += 1
            out += params[param_idx].astype("<f4").tobytes()  # b
            param_idx += 1
    # linear weights and biases
    out += params[-2].astype("<f4").tobytes()  # W_lin (F, 2) row-major
    out += params[-1].astype("<f4").tobytes()  # b_lin (2,)

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for anomaly detection.
 * ./infer weights.bin in.rec N
 * Weights format: magic 0x434E4E31, d, num_filters (24);
 * float32: mean[d], std[d], conv_w[120], conv_b[24], lin_w[24*2], lin_b[2].
 * Hardcoded architecture: kernel sizes 3,5,7 with 8 filters each. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], num_filters = hd[2];
    if (d != 64 || num_filters != 24) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // Expected size: 12 + (64+64+120+24+48+2)*4 = 1300
    if (nw != 1300) { fprintf(stderr, "bad weights size %ld\n", nw); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + 120;
    const float *lin_w = conv_b + num_filters;
    const float *lin_b = lin_w + num_filters * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Hardcoded kernel sizes and filter counts
    const int kernel_sizes[3] = {3, 5, 7};
    const int filters_per_size[3] = {8, 8, 8};
    const int num_kernel_groups = 3;

    float norm_in[64];
    float features[24];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            norm_in[j] = (v - mean[j]) / std[j];
        }

        // Convolution + ReLU + GlobalAvgPool
        int filter_idx = 0;
        int weight_offset = 0;
        for (int g = 0; g < num_kernel_groups; g++) {
            int ksize = kernel_sizes[g];
            int fcount = filters_per_size[g];
            int L = d - ksize + 1;
            for (int f = 0; f < fcount; f++) {
                const float *w = conv_w + weight_offset;
                float b = conv_b[filter_idx];
                weight_offset += ksize;
                float sum = 0.0f;
                for (int t = 0; t < L; t++) {
                    float acc = b;
                    for (int j = 0; j < ksize; j++) {
                        acc += norm_in[t + j] * w[j];
                    }
                    if (acc < 0.0f) acc = 0.0f;
                    sum += acc;
                }
                features[filter_idx] = sum / L;
                filter_idx++;
            }
        }

        // Linear layer
        for (int c = 0; c < 2; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < num_filters; f++) {
                acc += features[f] * lin_w[f * 2 + c];
            }
            scores[c] = acc;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```