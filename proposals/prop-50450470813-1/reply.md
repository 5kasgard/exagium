```hypothesis
Family: label-cnn1d (1D convolutional network with global average pooling).
Why: The data are 64-sample temporal windows; a small 1D CNN can learn local anomaly patterns (spikes, level shifts, frequency changes) better than per-byte linear models. With 8 filters of kernel 5, global pooling, and a linear head, the model has only ~66 parameters, keeping inference fast while capturing temporal structure.
Failure indicator: If dev accuracy does not exceed the label-linear baseline (or matches it but with higher per-item instruction count), the family does not justify its complexity.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: dequantize -> Conv1D(8 filters, kernel=5, padding=same) -> ReLU -> GlobalAvgPool -> Linear(2).
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Exported weights: magic=0x434E4E31, d, C, F, K; float32 W_conv[K*F], b_conv[F], W_lin[F*C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on tuning split: last 20% of train.in)
F = 8          # number of filters
K = 5          # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    """Convert uint8 bytes to float32 using inverse of (x+4)/8*255 clipped."""
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64

    # Dequantize
    X = dequantize(X_bytes)  # (N, 64)

    # Split tuning set (last 20% by file order)
    n = X.shape[0]
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # Conv: (K, 1, F) -> flatten to (K, F)
    W_conv = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # Linear: (F, C)
    W_lin = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch, training=True):
        """X_batch: (B, 64) -> returns scores (B, C), and cache for backward."""
        B = X_batch.shape[0]
        # Reshape to (B, 64, 1)
        x = X_batch[:, :, None]  # (B, 64, 1)
        # Conv1D with padding='same', zero padding
        pad = K // 2
        x_pad = np.pad(x, ((0,0), (pad, pad), (0,0)), mode='constant')  # (B, 64+K-1, 1)
        # Convolution: for each filter, slide kernel
        conv = np.zeros((B, 64, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv[:, :, f] += x_pad[:, k:k+64, 0] * W_conv[k, f]
        conv += b_conv
        # ReLU
        h = np.maximum(conv, 0)
        # Global average pooling
        pool = h.mean(axis=1)  # (B, F)
        # Linear
        scores = pool @ W_lin + b_lin  # (B, C)
        cache = (x, conv, h, pool) if training else None
        return scores, cache

    def loss_and_grad(scores, y_batch, cache):
        B = scores.shape[0]
        # Softmax cross-entropy
        max_s = scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        grad_scores = probs / B  # (B, C)

        # Backprop through linear
        x, conv, h, pool = cache
        grad_W_lin = pool.T @ grad_scores  # (F, C)
        grad_b_lin = grad_scores.sum(axis=0)  # (C,)
        grad_pool = grad_scores @ W_lin.T  # (B, F)

        # Backprop through global average pooling
        grad_h = grad_pool[:, None, :] / 64.0  # (B, 1, F) -> broadcast to (B, 64, F)

        # Backprop through ReLU
        grad_conv = grad_h * (conv > 0)

        # Backprop through convolution
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = grad_conv.sum(axis=(0,1))  # (F,)
        B, _, _ = x.shape
        pad = K // 2
        x_pad = np.pad(x, ((0,0), (pad, pad), (0,0)), mode='constant')
        for f in range(F):
            for k in range(K):
                grad_W_conv[k, f] = (x_pad[:, k:k+64, 0] * grad_conv[:, :, f]).sum()
        # L2 regularization
        grad_W_conv += L2 * W_conv
        grad_W_lin += L2 * W_lin

        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

    t = 0
    n_train = X_train.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
    for epoch in range(epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_train[idx]
            y_batch = y_train[idx]
            scores, cache = forward(x_batch)
            grads = loss_and_grad(scores, y_batch, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training, retrain on full dataset? The contract says: "choose them on the card's tuning split only, then train on all of train."
    # We'll retrain on full data with same hyperparameters (but same number of epochs? We'll just continue training on full data for same number of epochs).
    # However, the label-linear example trains only once on all data. The tuning split is for choosing settings, not for early stopping.
    # Since we already hardcoded settings, we can just train on full data from scratch.
    # But we already used tuning split for validation? We didn't use it for early stopping. We'll retrain on full data for the same epochs.
    # Let's retrain on full data.
    X_full, y_full = X, y
    n_full = n
    # Re-initialize weights
    W_conv = (rng.uniform(-1, 1, (K, F)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_full))
    for epoch in range(epochs):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_full[idx]
            y_batch = y_full[idx]
            scores, cache = forward(x_batch)
            grads = loss_and_grad(scores, y_batch, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    # Flatten in order: W_conv (K*F), b_conv (F), W_lin (F*C), b_lin (C)
    flat = np.concatenate([
        W_conv.ravel(),      # K*F
        b_conv.ravel(),      # F
        W_lin.ravel(),       # F*C
        b_lin.ravel()        # C
    ]).astype(np.float32)
    header = struct.pack("<5i", magic, d, C, F, K)
    out = header + flat.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes (quantized samples). Output: 1 byte class (0 or 1).
 * Weight format: magic=0x434E4E31, int32 d, C, F, K; float32 W_conv[K*F], b_conv[F], W_lin[F*C], b_lin[C].
 * Dequantization: x = (byte/255.0)*8.0 - 4.0. Conv1D with zero padding, ReLU, global avg pool, linear. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected_floats = (long)K * F + F + (long)F * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)K * F;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input_f = malloc(64 * sizeof(float));
    float *conv_out = malloc(64 * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Dequantize
        for (int j = 0; j < 64; j++) {
            input_f[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }
        // Conv1D with zero padding (padding = K/2 = 2)
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < 64; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < 64) {
                        sum += input_f[idx] * W_conv[kk * F + f];
                    }
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }
        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < 64; t++) sum += conv_out[t * F + f];
            pool[f] = sum / 64.0f;
        }
        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_lin[f * C + c];
            scores[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(input_f); free(conv_out); free(pool); free(scores);
    if (x) free(x);
    return 0;
}
```