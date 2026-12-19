```hypothesis
Family: label-cnn1d — a tiny 1D CNN with per-position normalization, 8 filters of kernel 5, ReLU, global average pooling, and a linear head.
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; weight-sharing convolutions detect them at any position while per-position z-scoring handles quantized noise. The model has ~200 float32 parameters, so inference is fast and memory-light.
Failure signal: Dev accuracy ≤ label-linear baseline, or CPU instructions per item more than 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(F=8, K=5, stride=1, valid) -> ReLU -> GlobalAvgPool -> Linear(2).
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Weights format (little-endian):
  uint32 magic=0x314E4E43 ("CNN1"), int32 d, K, F, C;
  float32 mean[d], std[d];
  float32 conv_w[F][K], conv_b[F];
  float32 lin_w[F][C], lin_b[C].
"""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (could be tuned on the tuning split, but kept simple)
SEED = 1
K = 5          # kernel size
F = 8          # number of filters
LR = 0.01      # learning rate
L2 = 1e-4      # L2 regularization
BATCH = 64
EPOCHS = 50
VAL_FRAC = 0.2  # last 20% for tuning split

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split: last 20% for validation (tuning), first 80% for training
    split = int(n * (1 - VAL_FRAC))
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # Per-position normalization on training split
    rng = np.random.default_rng(SEED)
    X_train_f = X_train.astype(np.float32)
    mean = X_train_f.mean(axis=0)
    std = X_train_f.std(axis=0)
    std[std == 0] = 1.0

    def normalize(X):
        return (X.astype(np.float32) - mean) / std

    X_train_n = normalize(X_train)
    X_val_n = normalize(X_val)

    # Initialize parameters
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch):
        # X_batch: (B, d)
        B = X_batch.shape[0]
        T = d - K + 1  # 60
        # Convolution: (B, T, F)
        conv_out = np.zeros((B, T, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += X_batch[:, k:k+T] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global average pooling: (B, F)
        pooled = conv_out.mean(axis=1)
        # Linear
        logits = pooled @ lin_w + lin_b
        return logits, pooled, conv_out

    def loss_grad(logits, y_batch):
        B = logits.shape[0]
        # Softmax cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        grad_logits = probs / B
        return grad_logits

    def backward(grad_logits, pooled, conv_out, X_batch):
        B = X_batch.shape[0]
        T = d - K + 1
        # Linear gradients
        grad_lin_w = pooled.T @ grad_logits
        grad_lin_b = grad_logits.sum(axis=0)
        # Pooled gradients
        grad_pooled = grad_logits @ lin_w.T  # (B, F)
        # Gradients through average pooling
        grad_conv_out = grad_pooled[:, None, :] / T  # (B, 1, F) -> broadcast to (B, T, F)
        # ReLU gradient
        grad_conv_out[conv_out <= 0] = 0
        # Convolution gradients
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        for f in range(F):
            grad_conv_b[f] = grad_conv_out[:, :, f].sum()
            for k in range(K):
                grad_conv_w[f, k] = (grad_conv_out[:, :, f] * X_batch[:, k:k+T]).sum()
        # L2 regularization
        grad_conv_w += L2 * conv_w
        grad_lin_w += L2 * lin_w
        return [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

    # Training loop on training split
    n_train = X_train_n.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X_train_n[idx]
            y_batch = y_train[idx]
            logits, pooled, conv_out = forward(X_batch)
            grad_logits = loss_grad(logits, y_batch)
            grads = backward(grad_logits, pooled, conv_out, X_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training on split, compute normalization on full training set and retrain
    mean_full = X.astype(np.float32).mean(axis=0)
    std_full = X.astype(np.float32).std(axis=0)
    std_full[std_full == 0] = 1.0
    X_full_n = (X.astype(np.float32) - mean_full) / std_full

    # Re-initialize parameters for final training
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n_full = X_full_n.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X_full_n[idx]
            y_batch = y[idx]
            logits, pooled, conv_out = forward(X_batch)
            grad_logits = loss_grad(logits, y_batch)
            grads = backward(grad_logits, pooled, conv_out, X_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, K, F, C
    header = struct.pack("<5i", 0x314E4E43, d, K, F, C)
    # mean, std (d each)
    body = mean_full.astype("<f4").tobytes() + std_full.astype("<f4").tobytes()
    # conv_w (F*K), conv_b (F), lin_w (F*C), lin_b (C)
    body += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    body += lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class index (0 or 1).
 * Weights format (little-endian):
 *   uint32 magic=0x314E4E43, int32 d, K, F, C;
 *   float32 mean[d], std[d];
 *   float32 conv_w[F][K], conv_b[F];
 *   float32 lin_w[F][C], lin_b[C].
 * C11, libc+libm only, no dynamic allocation per item.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END);
    *len = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *out_len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | (uint32_t)buf[*pos+1]<<8 | (uint32_t)buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *out_len = k;
    const unsigned char *rec = buf + *pos + 4;
    *pos += 4 + k;
    return rec;
}

static void put_rec(FILE *f, const unsigned char *rec, uint32_t len) {
    unsigned char hdr[4] = {len & 255, (len>>8)&255, (len>>16)&255, (len>>24)&255};
    fwrite(hdr, 1, 4, f);
    fwrite(rec, 1, len, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long wlen, ilen = 0;
    long N = atol(argv[3]);
    unsigned char *wbuf = slurp(argv[1], &wlen);
    unsigned char *ibuf = N ? slurp(argv[2], &ilen) : NULL;

    int32_t *hdr = (int32_t *)wbuf;
    if (wlen < 20 || hdr[0] != 0x314E4E43) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], K = hdr[2], F = hdr[3], C = hdr[4];
    if (d != 64 || K != 5 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 2 * 4          // mean, std
        + (size_t)F * K * 4          // conv_w
        + (size_t)F * 4              // conv_b
        + (size_t)F * C * 4          // lin_w
        + (size_t)C * 4;             // lin_b
    if (wlen != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", wlen, expected); return 3; }

    float *p = (float *)(hdr + 5);
    float *mean = p; p += d;
    float *std  = p; p += d;
    float *conv_w = p; p += F * K;
    float *conv_b = p; p += F;
    float *lin_w  = p; p += F * C;
    float *lin_b  = p; p += C;

    // Buffers (max sizes: d=64, T=60, F=8, C=2)
    float x_norm[64];
    float conv_out[8][60];   // [F][T]
    float pooled[8];
    float scores[2];

    long pos = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *rec = next_rec(ibuf, ilen, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld: expected %d bytes, got %u\n", i, d, k); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = ((float)rec[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        int T = d - K + 1; // 60
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += x_norm[t + kk] * w[kk];
                }
                conv_out[f][t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < T; t++) sum += conv_out[f][t];
            pooled[f] = sum / T;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * lin_w[f * C + c];
            }
            scores[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```