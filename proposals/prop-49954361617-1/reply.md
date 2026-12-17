```hypothesis
Family: label-cnn1d (1D convolution + global average pooling + linear).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small convolutional kernel can detect more effectively than per-position linear weights. A tiny CNN (kernel=3, 16 filters) adds minimal parameters and inference cost while capturing shift-invariant features.
Failure signal: Dev accuracy does not exceed label-linear by ≥0.5% absolute, or inference instructions per item exceed label-linear by >2×.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score normalization -> Conv1d(kernel=3, in=1, out=16, bias) -> ReLU
-> GlobalAveragePool -> Linear(16->2). Trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=50).
Weights format (little-endian):
  magic: uint32 = 0x434E4E31 ('CNN1')
  d: uint8 = 64 (input length)
  K: uint8 = 3 (kernel size)
  C1: uint8 = 16 (num filters)
  C: uint8 = 2 (num classes)
  mean[d]: float32
  std[d]: float32
  W_conv[C1][K]: float32
  b_conv[C1]: float32
  W_lin[C][C1]: float32
  b_lin[C]: float32
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 50
KERNEL = 3
FILTERS = 16
VAL_SPLIT = 0.2  # last 20% for tuning (hyperparameters fixed after tuning)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 64 and card["classes"] == 2

    # Split for validation (last 20% in file order)
    val_n = int(n * VAL_SPLIT)
    train_n = n - val_n
    X_train, y_train = X[:train_n], y[:train_n]
    X_val, y_val = X[train_n:], y[train_n:]

    # Per-position normalization on training split
    mu = X_train.mean(axis=0).astype(np.float32)
    sd = X_train.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X_):
        return ((X_.astype(np.float32) - mu) / sd).reshape(-1, d, 1)  # (N, d, 1)

    X_train_n = normalize(X_train)
    X_val_n = normalize(X_val)

    # Model parameters
    rng = np.random.default_rng(SEED)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL, 1)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / FILTERS), (2, FILTERS)).astype(np.float32)
    b_lin = np.zeros(2, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):
        # Xb: (B, d, 1)
        B = Xb.shape[0]
        # Conv1d: (B, d-K+1, FILTERS)
        out_len = d - KERNEL + 1
        conv_out = np.zeros((B, out_len, FILTERS), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                conv_out[:, :, f] += Xb[:, k:k+out_len, 0] * W_conv[f, k, 0]
        conv_out += b_conv
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # Global average pooling
        pooled = conv_out.mean(axis=1)  # (B, FILTERS)
        # Linear
        logits = pooled @ W_lin.T + b_lin  # (B, 2)
        return logits, conv_out, pooled

    def softmax_cross_entropy(logits, yb):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(yb)), yb] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(yb)), yb] -= 1.0
        grad /= len(yb)
        return loss, grad, probs

    def backward(grad_logits, conv_out, pooled, Xb):
        # grad_logits: (B, 2)
        # Linear gradients
        grad_W_lin = grad_logits.T @ pooled + L2 * W_lin
        grad_b_lin = grad_logits.sum(axis=0)
        # Pooled gradients
        grad_pooled = grad_logits @ W_lin  # (B, FILTERS)
        # Pooling gradients (average)
        B, out_len, _ = conv_out.shape
        grad_conv_out = grad_pooled[:, None, :] / out_len  # (B, out_len, FILTERS)
        # ReLU gradients
        grad_conv_out[conv_out <= 0] = 0
        # Conv gradients
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        grad_Xb = np.zeros_like(Xb)
        for f in range(FILTERS):
            grad_b_conv[f] = grad_conv_out[:, :, f].sum()
            for k in range(KERNEL):
                grad_W_conv[f, k, 0] = (grad_conv_out[:, :, f] * Xb[:, k:k+out_len, 0]).sum() + L2 * W_conv[f, k, 0]
                grad_Xb[:, k:k+out_len, 0] += grad_conv_out[:, :, f] * W_conv[f, k, 0]
        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin], grad_Xb

    t = 0
    best_val_acc = 0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_train_n[idx], y_train[idx]
            logits, conv_out, pooled = forward(Xb)
            loss, grad_logits, _ = softmax_cross_entropy(logits, yb)
            grads, _ = backward(grad_logits, conv_out, pooled, Xb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy
        val_logits, _, _ = forward(X_val_n)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full dataset with best hyperparameters (same epochs, but we can just use the best params from validation)
    # Since we are to train on all train after choosing settings, we do a final training on all data.
    # For simplicity, we continue training on full data for a few more epochs? But contract says choose settings on tuning split, then train on all.
    # We'll just use the best_params as initialization and train on full data for EPOCHS more.
    # However, to keep deterministic and simple, we'll just train on full data from scratch with the same hyperparameters (which were chosen via validation).
    # We already have the best_params from validation; we can use them as final weights.
    # But we must ensure the final weights are trained on all data. Let's do a quick fine-tune on all data.
    X_all_n = normalize(X)
    params = best_params
    W_conv, b_conv, W_lin, b_lin = params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_all_n[idx], y[idx]
            logits, conv_out, pooled = forward(Xb)
            loss, grad_logits, _ = softmax_cross_entropy(logits, yb)
            grads, _ = backward(grad_logits, conv_out, pooled, Xb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, K, C1, C
    header = struct.pack("<IBBBB", 0x434E4E31, d, KERNEL, FILTERS, 2)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   uint32 magic = 0x434E4E31
 *   uint8 d, K, C1, C
 *   float32 mean[d], std[d]
 *   float32 W_conv[C1][K] (row-major: filter, kernel)
 *   float32 b_conv[C1]
 *   float32 W_lin[C][C1]
 *   float32 b_lin[C]
 */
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
    if (nw < 5) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = wb[4], K = wb[5], C1 = wb[6], C = wb[7];
    if (d != 64 || K != 3 || C1 != 16 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    size_t expected = 5 + d*2*4 + C1*K*4 + C1*4 + C*C1*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 5);
    const float *std = mean + d;
    const float *W_conv = (const float *)(std + d);
    const float *b_conv = W_conv + C1 * K;
    const float *W_lin = b_conv + C1;
    const float *b_lin = W_lin + C * C1;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * C1 * sizeof(float));
    float *pooled = malloc(C1 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];
        // Conv1d + ReLU
        int out_len = d - K + 1;
        for (int f = 0; f < C1; f++) {
            for (int t = 0; t < out_len; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[t + kk] * W_conv[f * K + kk];
                }
                conv_out[t * C1 + f] = sum > 0 ? sum : 0;
            }
        }
        // Global average pooling
        for (int f = 0; f < C1; f++) {
            float sum = 0;
            for (int t = 0; t < out_len; t++) sum += conv_out[t * C1 + f];
            pooled[f] = sum / out_len;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < C1; f++) sum += pooled[f] * W_lin[c * C1 + f];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```