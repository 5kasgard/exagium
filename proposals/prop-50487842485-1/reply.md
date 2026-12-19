```hypothesis
Family: label-cnn1d (1D convolution + global pooling for fixed-length ordinal sequences).
Why: Anomalies are local (spike) or global (level shift, frequency change) temporal patterns; a small 1D CNN with kernel size 3 can detect edges, spikes, and frequency shifts better than a linear per-position model. Global average pooling yields translation-invariant features for the final linear classifier.
Failure: If dev accuracy does not exceed label-linear by at least 1% (absolute) or if CPU cost per item exceeds 2x label-linear.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for anomaly detection on 64-byte windows.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(1->8, k=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(8->2).
Hyperparameters chosen on last 20% of train.in (validation), then retrained on all train.in.
Exported weights: magic 0x434E4E31, dims, mean[64], std[64], conv_w[8,1,3], conv_b[8], fc_w[2,8], fc_b[2] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
VAL_FRACTION = 0.2  # last 20% for validation
IN_CHANNELS = 1
OUT_CHANNELS = 8
KERNEL_SIZE = 3
PADDING = 1
NUM_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    return (X - mean) / std


def conv1d_forward(x, w, b):  # x: (N, L), w: (C_out, C_in, K), b: (C_out,)
    N, L = x.shape
    C_out, C_in, K = w.shape
    assert C_in == 1
    pad = PADDING
    L_out = L + 2 * pad - K + 1
    out = np.zeros((N, C_out, L_out), dtype=np.float32)
    x_pad = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    for c in range(C_out):
        for k in range(K):
            out[:, c, :] += x_pad[:, k:k + L_out] * w[c, 0, k]
        out[:, c, :] += b[c]
    return out


def relu(x):
    return np.maximum(x, 0)


def global_avg_pool(x):  # x: (N, C, L)
    return x.mean(axis=2)


def linear_forward(x, w, b):  # x: (N, D), w: (C, D), b: (C,)
    return x @ w.T + b


def softmax_cross_entropy_grad(logits, y):  # logits: (N, C), y: (N,)
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N


def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)


def train_loop(X, y, rng, epochs, verbose=False):
    # Initialize parameters
    # Conv: He initialization for ReLU
    fan_in = IN_CHANNELS * KERNEL_SIZE
    conv_w = rng.normal(0, math.sqrt(2.0 / fan_in), (OUT_CHANNELS, IN_CHANNELS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(OUT_CHANNELS, dtype=np.float32)
    # Linear: Xavier
    fan_in_fc = OUT_CHANNELS
    fc_w = rng.normal(0, math.sqrt(2.0 / (fan_in_fc + NUM_CLASSES)), (NUM_CLASSES, OUT_CHANNELS)).astype(np.float32)
    fc_b = np.zeros(NUM_CLASSES, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n = X.shape[0]
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]

            # Forward
            conv_out = conv1d_forward(x_batch, conv_w, conv_b)  # (B, C_out, L)
            relu_out = relu(conv_out)
            pooled = global_avg_pool(relu_out)  # (B, C_out)
            logits = linear_forward(pooled, fc_w, fc_b)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)  # (B, C)

            # Backward linear
            grad_fc_w = grad_logits.T @ pooled + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w  # (B, C_out)

            # Backward global avg pool
            grad_relu = grad_pooled[:, :, None] / conv_out.shape[2]  # (B, C_out, L)

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            x_pad = np.pad(x_batch, ((0, 0), (PADDING, PADDING)), mode='constant')
            for c in range(OUT_CHANNELS):
                for k in range(KERNEL_SIZE):
                    grad_conv_w[c, 0, k] = np.sum(grad_conv[:, c, :] * x_pad[:, k:k + conv_out.shape[2]])
                grad_conv_b[c] = np.sum(grad_conv[:, c, :])
            grad_conv_w += L2 * conv_w

            # Adam update
            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    return params


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert all(t == "ordinal" for t in card["input"]["types"])
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = X_bytes.shape[0]
    val_size = int(n * VAL_FRACTION)
    train_size = n - val_size

    # Split: first 80% train, last 20% validation (file order)
    X_train_bytes = X_bytes[:train_size]
    y_train = y[:train_size]
    X_val_bytes = X_bytes[train_size:]
    y_val = y[train_size:]

    # Compute per-position mean/std on training split
    X_train = X_train_bytes.astype(np.float32)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0

    X_train_norm = normalize(X_train, mean, std)
    X_val_norm = normalize(X_val_bytes.astype(np.float32), mean, std)

    rng = np.random.default_rng(SEED)

    # Train on validation split to pick best epoch
    best_acc = -1.0
    best_epoch = 1
    best_params = None

    # We'll train incrementally and evaluate on validation each epoch
    # Re-initialize for each epoch count? Instead, train once with early stopping.
    # But we need to retrain on full data for the chosen number of epochs.
    # So we do a full training run on the training split with validation monitoring.
    params = [None] * 4
    # Initialize
    fan_in = IN_CHANNELS * KERNEL_SIZE
    conv_w = rng.normal(0, math.sqrt(2.0 / fan_in), (OUT_CHANNELS, IN_CHANNELS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(OUT_CHANNELS, dtype=np.float32)
    fan_in_fc = OUT_CHANNELS
    fc_w = rng.normal(0, math.sqrt(2.0 / (fan_in_fc + NUM_CLASSES)), (NUM_CLASSES, OUT_CHANNELS)).astype(np.float32)
    fc_b = np.zeros(NUM_CLASSES, dtype=np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X_train_norm[idx]
            y_batch = y_train[idx]

            # Forward
            conv_out = conv1d_forward(x_batch, params[0], params[1])
            relu_out = relu(conv_out)
            pooled = global_avg_pool(relu_out)
            logits = linear_forward(pooled, params[2], params[3])

            # Gradients
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)

            grad_fc_w = grad_logits.T @ pooled + L2 * params[2]
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ params[2]

            grad_relu = grad_pooled[:, :, None] / conv_out.shape[2]
            grad_conv = grad_relu * (conv_out > 0)

            grad_conv_w = np.zeros_like(params[0])
            grad_conv_b = np.zeros_like(params[1])
            x_pad = np.pad(x_batch, ((0, 0), (PADDING, PADDING)), mode='constant')
            for c in range(OUT_CHANNELS):
                for k in range(KERNEL_SIZE):
                    grad_conv_w[c, 0, k] = np.sum(grad_conv[:, c, :] * x_pad[:, k:k + conv_out.shape[2]])
                grad_conv_b[c] = np.sum(grad_conv[:, c, :])
            grad_conv_w += L2 * params[0]

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validate
        conv_out_val = conv1d_forward(X_val_norm, params[0], params[1])
        relu_out_val = relu(conv_out_val)
        pooled_val = global_avg_pool(relu_out_val)
        logits_val = linear_forward(pooled_val, params[2], params[3])
        acc = accuracy(logits_val, y_val)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    # Retrain on full dataset for best_epoch epochs
    X_full = X_bytes.astype(np.float32)
    mean_full = X_full.mean(axis=0)
    std_full = X_full.std(axis=0)
    std_full[std_full == 0] = 1.0
    X_full_norm = normalize(X_full, mean_full, std_full)

    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    fan_in = IN_CHANNELS * KERNEL_SIZE
    conv_w = rng.normal(0, math.sqrt(2.0 / fan_in), (OUT_CHANNELS, IN_CHANNELS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(OUT_CHANNELS, dtype=np.float32)
    fan_in_fc = OUT_CHANNELS
    fc_w = rng.normal(0, math.sqrt(2.0 / (fan_in_fc + NUM_CLASSES)), (NUM_CLASSES, OUT_CHANNELS)).astype(np.float32)
    fc_b = np.zeros(NUM_CLASSES, dtype=np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X_full_norm[idx]
            y_batch = y[idx]

            conv_out = conv1d_forward(x_batch, params[0], params[1])
            relu_out = relu(conv_out)
            pooled = global_avg_pool(relu_out)
            logits = linear_forward(pooled, params[2], params[3])

            grad_logits = softmax_cross_entropy_grad(logits, y_batch)

            grad_fc_w = grad_logits.T @ pooled + L2 * params[2]
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ params[2]

            grad_relu = grad_pooled[:, :, None] / conv_out.shape[2]
            grad_conv = grad_relu * (conv_out > 0)

            grad_conv_w = np.zeros_like(params[0])
            grad_conv_b = np.zeros_like(params[1])
            x_pad = np.pad(x_batch, ((0, 0), (PADDING, PADDING)), mode='constant')
            for c in range(OUT_CHANNELS):
                for k in range(KERNEL_SIZE):
                    grad_conv_w[c, 0, k] = np.sum(grad_conv[:, c, :] * x_pad[:, k:k + conv_out.shape[2]])
                grad_conv_b[c] = np.sum(grad_conv[:, c, :])
            grad_conv_w += L2 * params[0]

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    conv_w, conv_b, fc_w, fc_b = params
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<7i", magic, 64, IN_CHANNELS, OUT_CHANNELS, KERNEL_SIZE, PADDING, NUM_CLASSES)
    body = (
        mean_full.astype("<f4").tobytes() +
        std_full.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer.c: 1D CNN with global average pooling for 64-byte ordinal sequences.
 * ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class index (0 or 1). */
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
    if (nw < 28) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int L = hd[1], C_in = hd[2], C_out = hd[3], K = hd[4], pad = hd[5], C = hd[6];
    if (L != 64 || C_in != 1 || C_out != 8 || K != 3 || pad != 1 || C != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 28 + (64 + 64 + C_out * C_in * K + C_out + C * C_out + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 28);
    const float *std = mean + 64;
    const float *conv_w = std + 64;
    const float *conv_b = conv_w + C_out * C_in * K;
    const float *fc_w = conv_b + C_out;
    const float *fc_b = fc_w + C * C_out;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(C_out * L * sizeof(float));
    float *pooled = malloc(C_out * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // Normalize
        float xnorm[64];
        for (int j = 0; j < L; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D with padding=1
        int L_out = L + 2 * pad - K + 1; // = 64
        for (int c = 0; c < C_out; c++) {
            for (int t = 0; t < L_out; t++) {
                float sum = conv_b[c];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < L) {
                        sum += xnorm[idx] * conv_w[(c * C_in * K) + kk];
                    }
                }
                conv_out[c * L_out + t] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // Global average pooling
        for (int c = 0; c < C_out; c++) {
            float sum = 0;
            for (int t = 0; t < L_out; t++) sum += conv_out[c * L_out + t];
            pooled[c] = sum / L_out;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int d = 0; d < C_out; d++) sum += pooled[d] * fc_w[c * C_out + d];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```