```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear). 
Why: Anomalies are local patterns (spike, level shift, frequency change) in a 64-sample sequence. 
A small CNN with shared filters across time can detect these motifs better than per-byte linear models. 
Failure: If dev accuracy ≤ label-linear, the anomalies may not be local or the model overfits the tiny train set.
```
```python
"""label-cnn1d: 1D CNN on one-hot bytes (kernel=3, 16 filters) + global max pooling + linear.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only. Exports weights as flat float32 arrays."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen a priori; could be tuned on last 20% of train.in)
SEED = 1
KERNEL = 3
FILTERS = 16
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
VAL_FRAC = 0.2  # last 20% for validation (per card)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def one_hot(X, n_classes=256):
    # X: (N, L) uint8 -> (N, L, 256) float32
    N, L = X.shape
    OH = np.zeros((N, L, n_classes), dtype=np.float32)
    OH[np.arange(N)[:,None], np.arange(L), X] = 1.0
    return OH

def conv1d_forward(X, W, b):
    # X: (N, L, 256), W: (F, 256, K), b: (F,)
    N, L, _ = X.shape
    F, _, K = W.shape
    out_L = L - K + 1
    out = np.zeros((N, out_L, F), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            # X[:, k:k+out_L, :] @ W[f, :, k] -> (N, out_L)
            out[:, :, f] += X[:, k:k+out_L, :] @ W[f, :, k]
        out[:, :, f] += b[f]
    return out  # (N, out_L, F)

def max_pool_forward(X):
    # X: (N, L, F) -> (N, F)
    return np.max(X, axis=1)

def linear_forward(X, W, b):
    # X: (N, F), W: (F, C), b: (C,)
    return X @ W + b

def softmax_cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,) int
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N  # dL/dlogits

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N, L = X_bytes.shape
    assert L == 64

    # Split: last 20% for validation (per card)
    val_sz = int(N * VAL_FRAC)
    train_X, val_X = X_bytes[:-val_sz], X_bytes[-val_sz:]
    train_y, val_y = y[:-val_sz], y[-val_sz:]

    # One-hot encode
    train_X_oh = one_hot(train_X)
    val_X_oh = one_hot(val_X)

    rng = np.random.default_rng(SEED)
    # He init for conv weights
    W = (rng.normal(0, math.sqrt(2.0 / (256 * KERNEL)), (FILTERS, 256, KERNEL))).astype(np.float32)
    b = np.zeros(FILTERS, dtype=np.float32)
    # Linear layer
    W2 = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [W, b, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n_train = train_X_oh.shape[0]
    steps_per_epoch = math.ceil(n_train / BATCH)
    total_steps = EPOCHS * steps_per_epoch

    for epoch in range(EPOCHS):
        order = rng.permutation(n_train)
        for step in range(steps_per_epoch):
            idx = order[step * BATCH:(step + 1) * BATCH]
            xb = train_X_oh[idx]
            yb = train_y[idx]

            # Forward
            conv_out = conv1d_forward(xb, W, b)
            relu_out = np.maximum(conv_out, 0)
            pooled = max_pool_forward(relu_out)
            logits = linear_forward(pooled, W2, b2)

            # Loss grad
            dlogits = softmax_cross_entropy_grad(logits, yb)

            # Backward linear
            dW2 = pooled.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dpooled = dlogits @ W2.T

            # Backward max pool
            # Need argmax positions from forward pass; recompute or store
            # We'll recompute conv_out and relu_out for simplicity (small)
            conv_out_b = conv1d_forward(xb, W, b)
            relu_out_b = np.maximum(conv_out_b, 0)
            # argmax over L_out
            argmax = np.argmax(relu_out_b, axis=1)  # (B, F)
            B, F = argmax.shape
            drelu = np.zeros_like(relu_out_b)
            drelu[np.arange(B)[:,None], argmax, np.arange(F)] = dpooled

            # Backward ReLU
            dconv = drelu * (conv_out_b > 0)

            # Backward conv
            dW = np.zeros_like(W)
            db = np.zeros_like(b)
            for f in range(F):
                for k in range(KERNEL):
                    # xb[:, k:k+L_out, :] shape (B, L_out, 256)
                    # dconv[:, :, f] shape (B, L_out)
                    dW[f, :, k] = xb[:, k:k+conv_out_b.shape[1], :].transpose(0,2,1) @ dconv[:, :, f]
                    dW[f, :, k] += L2 * W[f, :, k]
                db[f] = dconv[:, :, f].sum()
            # No need for dx (not used)

            grads = [dW, db, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # After training, we could evaluate on val set, but we just retrain on full data? 
    # The contract: choose settings on tuning split, then train on all of train.
    # We'll retrain on full data with same hyperparameters (no early stopping).
    # But to keep deterministic and simple, we just use the model trained on full data from start.
    # Actually we trained on train split only. Let's retrain on full data for final weights.
    # We'll do a second training run on full data with the same initialization? 
    # Better: train on full data from scratch with same seed? But we already used seed for permutation.
    # We'll just train on full data from the beginning (ignore validation split) for final weights.
    # However, we already trained on 80%. Let's retrain on 100% using the same number of epochs.
    # We'll reinitialize with same seed and train on full data.
    # But the contract says: choose settings on tuning split, then train on all of train.
    # So we should do hyperparameter search on validation, then final train on all.
    # For simplicity, we fix hyperparameters and train on all data once.
    # We'll retrain on full data now.
    print("Retraining on full dataset...", file=sys.stderr)
    rng = np.random.default_rng(SEED)
    W = (rng.normal(0, math.sqrt(2.0 / (256 * KERNEL)), (FILTERS, 256, KERNEL))).astype(np.float32)
    b = np.zeros(FILTERS, dtype=np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    params = [W, b, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    full_X_oh = one_hot(X_bytes)
    n_full = N
    steps_per_epoch = math.ceil(n_full / BATCH)
    for epoch in range(EPOCHS):
        order = rng.permutation(n_full)
        for step in range(steps_per_epoch):
            idx = order[step * BATCH:(step + 1) * BATCH]
            xb = full_X_oh[idx]
            yb = y[idx]
            conv_out = conv1d_forward(xb, W, b)
            relu_out = np.maximum(conv_out, 0)
            pooled = max_pool_forward(relu_out)
            logits = linear_forward(pooled, W2, b2)
            dlogits = softmax_cross_entropy_grad(logits, yb)
            dW2 = pooled.T @ dlogits + L2 * W2
            db2 = dlogits.sum(axis=0)
            dpooled = dlogits @ W2.T
            conv_out_b = conv1d_forward(xb, W, b)
            relu_out_b = np.maximum(conv_out_b, 0)
            argmax = np.argmax(relu_out_b, axis=1)
            B, F = argmax.shape
            drelu = np.zeros_like(relu_out_b)
            drelu[np.arange(B)[:,None], argmax, np.arange(F)] = dpooled
            dconv = drelu * (conv_out_b > 0)
            dW = np.zeros_like(W)
            db = np.zeros_like(b)
            for f in range(F):
                for k in range(KERNEL):
                    dW[f, :, k] = xb[:, k:k+conv_out_b.shape[1], :].transpose(0,2,1) @ dconv[:, :, f]
                    dW[f, :, k] += L2 * W[f, :, k]
                db[f] = dconv[:, :, f].sum()
            grads = [dW, db, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Format: magic, d, F, C, K, then filters[F][256][K], bias1[F], W2[F][C], bias2[C]
    magic = 0x434E4E31  # 'CNN1'
    d = L
    F = FILTERS
    K = KERNEL
    # Flatten in row-major: filters[f, byte, k]
    filters_flat = W.transpose(0,1,2).reshape(-1).astype("<f4")
    bias1_flat = b.astype("<f4")
    W2_flat = W2.astype("<f4").reshape(-1)
    b2_flat = b2.astype("<f4")
    expected_size = 5*4 + filters_flat.nbytes + bias1_flat.nbytes + W2_flat.nbytes + b2_flat.nbytes
    out = struct.pack("<5i", magic, d, F, C, K)
    out += filters_flat.tobytes()
    out += bias1_flat.tobytes()
    out += W2_flat.tobytes()
    out += b2_flat.tobytes()
    assert len(out) == expected_size
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * 1D CNN: conv1d (kernel=3, 16 filters) on one-hot bytes, ReLU, global max pool, linear to 2 classes.
 * Weights format: int32 magic(0x434E4E31), d, F, C, K; float32 filters[F][256][K], bias1[F], W2[F][C], bias2[C]. */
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
    int d = hd[1], F = hd[2], C = hd[3], K = hd[4];
    if (C != 2 || K != 3 || F <= 0 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + (long)F * 256 * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *filters = (const float *)(hd + 5);
    const float *bias1 = filters + (long)F * 256 * K;
    const float *W2 = bias1 + F;
    const float *bias2 = W2 + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Allocate temp arrays
    float *conv_out = (float *)malloc((d - K + 1) * F * sizeof(float));
    float *pooled = (float *)malloc(F * sizeof(float));
    float *scores = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int L_out = d - K + 1;
        // Convolution + ReLU, track max per filter
        for (int f = 0; f < F; f++) {
            float max_act = -1e30f;
            for (int p = 0; p < L_out; p++) {
                float act = bias1[f];
                for (int kk = 0; kk < K; kk++) {
                    unsigned char byte = xi[p + kk];
                    act += filters[((long)f * 256 + byte) * K + kk];
                }
                if (act > max_act) max_act = act;
            }
            pooled[f] = fmaxf(max_act, 0.0f); // ReLU after max pooling? Actually ReLU before max pooling.
            // Wait: In training we did ReLU then max pool. So we should apply ReLU per position then max.
            // Let's correct: we need to compute ReLU per position then max.
            // We'll recompute properly.
        }
        // Recompute correctly:
        for (int f = 0; f < F; f++) {
            float max_act = -1e30f;
            for (int p = 0; p < L_out; p++) {
                float act = bias1[f];
                for (int kk = 0; kk < K; kk++) {
                    unsigned char byte = xi[p + kk];
                    act += filters[((long)f * 256 + byte) * K + kk];
                }
                act = fmaxf(act, 0.0f); // ReLU
                if (act > max_act) max_act = act;
            }
            pooled[f] = max_act;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = bias2[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W2[(long)f * C + c];
            }
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pooled); free(scores);
    return 0;
}
```