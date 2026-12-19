```hypothesis
Family: label-cnn1d (1D CNN with global max pooling).  
Why: Anomalies are temporal patterns (spike, level shift, frequency change) that a linear per-position model cannot capture. A small 1D CNN with kernel size 3 learns local motifs; global max pooling aggregates them into a fixed-size representation, followed by a linear classifier. This adds minimal parameters (≈1k) and compute (≈2k FLOPs/item) while modeling time interactions.  
Failure signal: If dev accuracy ≤ label-linear (≈0.90) or instructions/item > 2× label-linear, the family does not justify its complexity.
```

```python
"""1D CNN with global max pooling for fixed-size byte sequences.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(K=16, kernel=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs up to 100 with early stopping on last 20% tuning split.
Weights format (little-endian):
  magic(0x314E4E43) d K kernel_size
  mean[d] std[d] (float32)
  conv_W[K, kernel_size] conv_b[K] fc_W[2, K] fc_b[2] (float32)
"""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
K = 16            # number of filters
KERNEL_SIZE = 3   # must be odd
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
VAL_FRACTION = 0.2   # last 20% for tuning split

MAGIC = 0x314E4E43  # 'CNN1' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sliding_window_view(x, window_shape, axis=1):
    """numpy.lib.stride_tricks.sliding_window_view compatible with older numpy."""
    try:
        from numpy.lib.stride_tricks import sliding_window_view as swv
        return swv(x, window_shape, axis=axis)
    except ImportError:
        # manual implementation for 1D windows on axis=1
        n, l = x.shape
        w = window_shape
        assert w <= l
        strides = (x.strides[0], x.strides[1], x.strides[1])
        shape = (n, l - w + 1, w)
        return np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position z-score normalization (using all training data for final model, but we need stats for tuning split too)
    # We'll compute mean/std on the entire training set (as the final model will use all data).
    # For tuning split we use the same normalization.
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mean) / std).astype(np.float32)  # (n, d)

    # Split: last 20% for validation (tuning split)
    split = n - n // 5
    train_idx = np.arange(split)
    val_idx = np.arange(split, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    n_train = X_train.shape[0]

    # Initialize weights
    # conv_W: (K, kernel_size), conv_b: (K,)
    # fc_W: (C, K), fc_b: (C,)
    scale_conv = math.sqrt(2.0 / (1 * KERNEL_SIZE))
    scale_fc = math.sqrt(2.0 / K)
    conv_W = (rng.normal(0, scale_conv, (K, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_W = (rng.normal(0, scale_fc, (C, K))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # For early stopping
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    # Precompute padded indices for convolution (pad=1 on both sides)
    # We'll implement forward/backward with explicit padding.

    def forward_batch(Xb):
        # Xb: (B, d)
        B = Xb.shape[0]
        # Pad: (B, d+2)
        X_pad = np.pad(Xb, ((0,0),(1,1)), mode='constant')
        # Windows: (B, d, KERNEL_SIZE)
        X_win = sliding_window_view(X_pad, KERNEL_SIZE, axis=1)  # (B, d, 3)
        # Convolution: (B, d, K)
        conv_out = np.einsum('bdk,kc->bdc', X_win, conv_W) + conv_b  # (B, d, K)
        relu_out = np.maximum(conv_out, 0)
        # Global max pooling over time (axis=1)
        pooled = np.max(relu_out, axis=1)  # (B, K)
        argmax = np.argmax(relu_out, axis=1)  # (B, K)
        # Linear
        scores = pooled @ fc_W.T + fc_b  # (B, C)
        return X_win, conv_out, relu_out, pooled, argmax, scores

    def loss_and_grad(Xb, yb):
        B = Xb.shape[0]
        X_win, conv_out, relu_out, pooled, argmax, scores = forward_batch(Xb)
        # Softmax cross-entropy
        max_scores = np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(scores - max_scores)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
        log_probs = -np.log(probs[np.arange(B), yb] + 1e-12)
        loss = np.mean(log_probs)
        # L2 regularization
        loss += 0.5 * L2 * (np.sum(conv_W**2) + np.sum(fc_W**2))

        # Backward
        d_scores = probs
        d_scores[np.arange(B), yb] -= 1.0
        d_scores /= B  # (B, C)

        d_fc_W = d_scores.T @ pooled + L2 * fc_W  # (C, K)
        d_fc_b = np.sum(d_scores, axis=0)  # (C,)
        d_pooled = d_scores @ fc_W  # (B, K)

        # Backprop through max pooling
        d_relu = np.zeros_like(relu_out)  # (B, d, K)
        for b in range(B):
            for k in range(K):
                t_idx = argmax[b, k]
                d_relu[b, t_idx, k] = d_pooled[b, k]

        # Backprop through ReLU
        d_conv = d_relu * (conv_out > 0)  # (B, d, K)

        # Backprop through convolution
        # d_conv_W = sum_b (X_win[b].T @ d_conv[b]) -> (KERNEL_SIZE, K) then transpose
        d_conv_W = np.einsum('bdk,bdc->kc', X_win, d_conv) + L2 * conv_W  # (K, KERNEL_SIZE)
        d_conv_b = np.sum(d_conv, axis=(0,1))  # (K,)

        # We don't need d_X for input normalization (fixed), so stop here.
        grads = [d_conv_W, d_conv_b, d_fc_W, d_fc_b]
        return loss, grads

    def evaluate(Xe, ye):
        _, _, _, pooled, _, scores = forward_batch(Xe)
        preds = np.argmax(scores, axis=1)
        return np.mean(preds == ye)

    # Training loop
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(n_train)
        epoch_loss = 0.0
        n_batches = 0
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            loss, grads = loss_and_grad(Xb, yb)
            epoch_loss += loss
            n_batches += 1
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        # Optional: early stopping if no improvement for 10 epochs
        if epoch - best_epoch >= 10:
            break

    # Retrain on all data for best_epoch epochs (deterministic: same seed, same order each epoch)
    # We'll just run the same training loop on full data for best_epoch epochs.
    # But to be exactly reproducible, we should reset Adam state and train from scratch on all data for best_epoch epochs.
    # However, the rule says "choose them on the card's tuning split only, then train on all of train".
    # So we pick the number of epochs (best_epoch) on the tuning split, then train on all data for that many epochs.
    # We'll do that.

    # Restore initial weights (same initialization)
    conv_W = (rng.normal(0, scale_conv, (K, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_W = (rng.normal(0, scale_fc, (C, K))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, fc_W, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n_all = n
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Final weights are in params
    conv_W, conv_b, fc_W, fc_b = params

    # Write weights.bin
    # Header: magic, d, K, KERNEL_SIZE (all int32)
    header = struct.pack("<4i", MAGIC, d, K, KERNEL_SIZE)
    # mean, std (float32)
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    # conv_W (K, KERNEL_SIZE), conv_b (K,), fc_W (C, K), fc_b (C,)
    body += conv_W.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    body += fc_W.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for label-cnn1d.
 * ./infer weights.bin in.rec N
 * Reads N records of 64 bytes each, writes N output records (1 byte class). */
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
    if (nw < 16 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], KS = hd[3];
    if (d != 64 || KS != 3) { fprintf(stderr, "unexpected d=%d KS=%d\n", d, KS); return 3; }
    // Expected size: header(16) + mean[64]*4 + std[64]*4 + conv_W[K*3]*4 + conv_b[K]*4 + fc_W[2*K]*4 + fc_b[2]*4
    long expected = 16 + 8L*d*4 + 4L*(K*KS + K + 2*K + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + K * KS;
    const float *fc_W = conv_b + K;
    const float *fc_b = fc_W + 2 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float x_norm[64];
    float conv_out[64];   // per filter, we compute max over time
    float pooled[16];     // K max 16

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            float s = std[j];
            x_norm[j] = (v - mean[j]) / (s != 0.0f ? s : 1.0f);
        }

        // For each filter, compute conv + ReLU + max over time
        for (int f = 0; f < K; f++) {
            float max_val = -1e30f;
            // Convolution with padding=1 (zero)
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                // kernel indices 0..2 correspond to t-1, t, t+1
                for (int ki = 0; ki < KS; ki++) {
                    int idx = t - 1 + ki;
                    if (idx >= 0 && idx < d) {
                        sum += x_norm[idx] * conv_W[f * KS + ki];
                    }
                }
                // ReLU
                if (sum < 0.0f) sum = 0.0f;
                if (sum > max_val) max_val = sum;
            }
            pooled[f] = max_val;
        }

        // Linear layer
        float scores[2];
        scores[0] = fc_b[0];
        scores[1] = fc_b[1];
        for (int f = 0; f < K; f++) {
            scores[0] += pooled[f] * fc_W[f];           // fc_W[0][f] = fc_W[f]
            scores[1] += pooled[f] * fc_W[K + f];       // fc_W[1][f] = fc_W[K+f]
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```