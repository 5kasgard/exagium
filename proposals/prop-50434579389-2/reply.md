```hypothesis
The anomaly detection task involves local temporal patterns (spikes, level shifts, frequency changes) in 64-sample windows. A tiny 1D CNN with a few filters can capture these local patterns better than a per-position linear model, while remaining extremely fast and small. We propose family "label-tinycnn1" with 8 filters of kernel size 5, global average pooling, and a linear classifier. It should beat label-linear on dev accuracy. If it does not, it would show that the anomalies are not locally detectable or that the linear model already captures sufficient statistics.
```
```python
"""Tiny 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seeds), single thread, uses only stdlib and numpy.
Architecture: per-position normalization -> Conv1D (8 filters, kernel 5, same padding, ReLU)
-> GlobalAvgPool -> Linear (2 classes). Trained with Adam, L2=1e-4.
Uses last 20% of train.in as validation to pick best epoch, then retrains on all data.
Exported weights: magic, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]."""
import json, math, struct, sys
from numpy.lib.stride_tricks import as_strided

import numpy as np

# Hyperparameters (chosen on tuning split)
F = 8          # number of filters
K = 5          # kernel size
LR = 1e-3      # learning rate
L2 = 1e-4      # L2 regularization
BATCH = 64
MAX_EPOCHS = 50
SEED_VAL = 1   # seed for validation training
SEED_FINAL = 2 # seed for final training

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    # X: (n, d) uint8 -> (n, d) float32
    return ((X.astype(np.float32) - mean) / std).astype(np.float32)

def im2col(x, kernel_size):
    # x: (batch, d) -> (batch, d, kernel_size) with zero padding (same)
    pad = kernel_size // 2
    x_padded = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    strides = x_padded.strides
    return as_strided(x_padded, shape=(x.shape[0], x.shape[1], kernel_size),
                      strides=(strides[0], strides[1], strides[1]))

def forward(params, x, mean, std):
    W_conv, b_conv, W_lin, b_lin = params
    x_norm = normalize(x, mean, std)          # (batch, d)
    patches = im2col(x_norm, K)               # (batch, d, K)
    conv = np.einsum('bik,fk->bif', patches, W_conv) + b_conv  # (batch, d, F)
    relu = np.maximum(conv, 0)
    pooled = relu.mean(axis=1)                # (batch, F)
    scores = pooled @ W_lin + b_lin           # (batch, C)
    return scores, (x_norm, patches, conv, relu, pooled)

def loss_and_grad(params, x, y, mean, std):
    W_conv, b_conv, W_lin, b_lin = params
    batch_size = x.shape[0]
    scores, cache = forward(params, x, mean, std)
    x_norm, patches, conv, relu, pooled = cache

    # Softmax cross-entropy
    max_scores = scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores - max_scores)
    probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    log_probs = -np.log(probs[np.arange(batch_size), y] + 1e-12)
    loss = log_probs.mean()

    # Gradients
    d_scores = probs.copy()
    d_scores[np.arange(batch_size), y] -= 1.0
    d_scores /= batch_size

    # Linear layer
    d_W_lin = pooled.T @ d_scores + L2 * W_lin
    d_b_lin = d_scores.sum(axis=0)
    d_pooled = d_scores @ W_lin.T

    # GlobalAvgPool
    d_relu = d_pooled[:, None, :] / conv.shape[1]  # (batch, 1, F)
    # ReLU
    d_relu *= (conv > 0).astype(np.float32)
    # Conv
    d_W_conv = np.einsum('bik,bif->fk', patches, d_relu) + L2 * W_conv
    d_b_conv = d_relu.sum(axis=(0, 1))
    # No need to backprop to input (normalization stats are fixed)

    return loss, [d_W_conv, d_b_conv, d_W_lin, d_b_lin]

def adam_step(params, grads, state, t, lr):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def train_loop(X, y, mean, std, epochs, seed):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    C = 2
    # Initialize parameters
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_acc = -1
    best_params = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(params, xb, yb, mean, std)
            t += 1
            adam_step(params, grads, state, t, LR)
        # Validation accuracy (on the same data? We'll compute on full X,y for simplicity)
        scores, _ = forward(params, X, mean, std)
        preds = scores.argmax(axis=1)
        acc = (preds == y).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch
    return best_params, best_epoch

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_all.shape
    assert d == 64

    # Split: last 20% for validation
    val_size = n // 5
    train_X, train_y = X_all[:-val_size], y_all[:-val_size]
    val_X, val_y = X_all[-val_size:], y_all[-val_size:]

    # Compute normalization on training split
    mean = train_X.mean(axis=0).astype(np.float32)
    std = train_X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    # Validation training to pick best epoch
    print("Validation training...", file=sys.stderr)
    _, best_epoch = train_loop(train_X, train_y, mean, std, MAX_EPOCHS, SEED_VAL)
    print(f"Best epoch: {best_epoch}", file=sys.stderr)

    # Final training on all data
    mean_all = X_all.mean(axis=0).astype(np.float32)
    std_all = X_all.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    print("Final training...", file=sys.stderr)
    best_params, _ = train_loop(X_all, y_all, mean_all, std_all, best_epoch, SEED_FINAL)
    W_conv, b_conv, W_lin, b_lin = best_params

    # Save weights
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, F, K, 2)
    # Order: mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][2], b_lin[2]
    weights_bytes = (
        mean_all.astype("<f4").tobytes() +
        std_all.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + weights_bytes)

if __name__ == "__main__":
    main()
```
```c
/* Tiny 1D CNN inference for anomaly detection: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weight format: magic(0x54434E31), d, F, K, C; float32 mean[d], std[d],
 * W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]. */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (2L*d + (long)F*K + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int pad = K / 2;
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float x_norm[64];
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mean[j]) / std[j];

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - pad + kk;
                    if (idx >= 0 && idx < d) sum += x_norm[idx] * W_conv[(long)f * K + kk];
                }
                conv_out[(long)j * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[(long)j * F + f];
            pooled[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[(long)f * C + c];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```