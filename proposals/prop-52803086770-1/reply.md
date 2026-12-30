```hypothesis
Family: anomcnn (1D CNN with 8 filters, kernel 5, ReLU, global max pooling, linear classifier).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes). A small CNN learns shift-invariant detectors for these, outperforming per-position logistic regression. The model is tiny (66 params) so inference is fast.
Failure signal: If dev accuracy ≤ 0.9695 (label-linear baseline), the CNN adds no value for this task.
```

```python
"""anomcnn: 1D CNN for anomaly detection on 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: input 64x1 -> per-position z-score -> Conv1D(8 filters, kernel 5, padding=2) -> ReLU -> GlobalMaxPool -> Linear(2) -> softmax.
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs up to 100 (early stop on validation split last 20%).
Weights format: magic 0x414E4F43, d=64, F=8, K=5, C=2; float32 arrays: mean[64], std[64], W_conv[F*K], b_conv[F], W_fc[F*C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
F = 8          # number of filters
K = 5          # kernel size
VAL_FRAC = 0.2 # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sliding_window(x, kernel):
    # x: (B, L, 1) -> (B, L, kernel) with zero padding
    B, L, _ = x.shape
    pad = kernel // 2
    x_pad = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    # use stride_tricks for efficient view
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(x_pad, (kernel, 1), axis=(1,2)).reshape(B, L, kernel)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: last 20% for validation (deterministic order)
    val_size = int(n * VAL_FRAC)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    X_train = X_bytes[train_idx].astype(np.float32)
    y_train = y[train_idx]
    X_val = X_bytes[val_idx].astype(np.float32)
    y_val = y[val_idx]

    # Per-position normalization on training set
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(X):
        return (X - mean) / std

    X_train_n = normalize(X_train)[..., None]  # (N, 64, 1)
    X_val_n = normalize(X_val)[..., None]

    # Initialize weights
    rng = np.random.default_rng(SEED)
    # He initialization for conv
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    b_conv = np.zeros(F, np.float32)
    # Xavier for fc
    W_fc = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X, training=True):
        # X: (B, 64, 1)
        B = X.shape[0]
        # Conv
        patches = sliding_window(X, K)          # (B, 64, K)
        conv_out = patches @ W_conv.T + b_conv  # (B, 64, F)
        relu_out = np.maximum(conv_out, 0)
        # Global max pool
        pool_out = relu_out.max(axis=1)         # (B, F)
        # FC
        logits = pool_out @ W_fc + b_fc         # (B, C)
        return conv_out, relu_out, pool_out, logits

    def loss_and_grad(X, y):
        B = X.shape[0]
        conv_out, relu_out, pool_out, logits = forward(X)
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
        # L2 regularization
        loss += 0.5 * L2 * (np.sum(W_conv**2) + np.sum(W_fc**2))

        # Gradients
        grad_logits = probs
        grad_logits[np.arange(B), y] -= 1.0
        grad_logits /= B

        # FC gradients
        grad_W_fc = pool_out.T @ grad_logits + L2 * W_fc
        grad_b_fc = grad_logits.sum(axis=0)

        # Pool gradients: max pool routes gradient to max position
        grad_pool = grad_logits @ W_fc.T  # (B, F)
        # Need indices of max in relu_out
        max_idx = relu_out.argmax(axis=1)  # (B, F)
        grad_relu = np.zeros_like(relu_out)
        for b in range(B):
            for f in range(F):
                grad_relu[b, max_idx[b, f], f] = grad_pool[b, f]

        # ReLU gradient
        grad_conv = grad_relu * (conv_out > 0)

        # Conv gradients: grad_W_conv = patches.T @ grad_conv (sum over batch and positions)
        # patches: (B, 64, K), grad_conv: (B, 64, F)
        # We want (F, K)
        grad_W_conv = np.zeros_like(W_conv)
        for f in range(F):
            grad_W_conv[f] = (patches * grad_conv[:, :, f:f+1]).sum(axis=(0,1))
        grad_W_conv += L2 * W_conv
        grad_b_conv = grad_conv.sum(axis=(0,1))

        return loss, [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

    def evaluate(X, y):
        _, _, _, logits = forward(X, training=False)
        preds = logits.argmax(axis=1)
        return (preds == y).mean()

    # Training on train split with validation
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    n_train = X_train_n.shape[0]

    for epoch in range(MAX_EPOCHS):
        # Shuffle training data
        perm = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = perm[s:s+BATCH]
            Xb = X_train_n[idx]
            yb = y_train[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        val_acc = evaluate(X_val_n, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]

    # Retrain on all data for best_epoch epochs
    X_all_n = normalize(X_bytes.astype(np.float32))[..., None]
    y_all = y
    n_all = X_all_n.shape[0]
    # Re-initialize with same seed for reproducibility
    rng = np.random.default_rng(SEED)
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    b_conv = np.zeros(F, np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(best_epoch):
        perm = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = perm[s:s+BATCH]
            Xb = X_all_n[idx]
            yb = y_all[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Final weights are in params
    W_conv, b_conv, W_fc, b_fc = params

    # Write weights.bin
    magic = 0x414E4F43  # 'ANOC'
    # Ensure little-endian
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* anomcnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1).
 * Weights format: magic 0x414E4F43, d=64, F=8, K=5, C=2;
 * float32: mean[64], std[64], W_conv[F*K], b_conv[F], W_fc[F*C], b_fc[C]. */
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
    if (nw < 20 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    // Expected weight size: header(20) + mean[64] + std[64] + W_conv[40] + b_conv[8] + W_fc[16] + b_fc[2] = 20 + 130*4 = 540 bytes
    long expected = 20 + (long)(d + d + F*K + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Temporary buffers
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input
        float x_norm[64];
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution with zero padding (pad=2)
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 2; // kernel centered
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * W_conv[f * K + kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        // FC layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * W_fc[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pool_out); free(logits);
    return 0;
}
```