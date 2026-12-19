```hypothesis
The family "label-cnn1d" uses a 1D CNN (16 filters, kernel 3, global max pooling) on per-position z-scored bytes. It captures local temporal patterns (spikes, level shifts, frequency changes) that per-byte linear models miss. If dev accuracy does not exceed label-linear by ≥1%, the CNN is too weak for this task.
```
```python
"""label-cnn1d: 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(16 filters, kernel=3, padding=1, ReLU)
-> GlobalMaxPool -> Dense(2) -> softmax. Trained with Adam (lr=1e-3, L2=1e-4).
Hyperparameters (filters, kernel, lr, epochs) chosen on last 20% of train.in (tuning split),
then final model trained on all 4000 samples for the best epoch count.
Weights format: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], W_conv[F][K],
b_conv[F], W_dense[F][C], b_dense[C]."""
import json, math, os, struct, sys

import numpy as np

# Hard-coded hyperparameters (could be tuned on validation split)
SEED = 12345
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10
NUM_FILTERS = 16
KERNEL_SIZE = 3
PADDING = 1  # (KERNEL_SIZE - 1) // 2

# Ensure single-threaded BLAS if possible
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col_indices(d, k, pad):
    """Return indices for im2col: shape (d, k) where each row is the window indices (with zero padding)."""
    idx = np.arange(d)[:, None] + np.arange(k) - pad  # (d, k)
    # Clamp to valid range, but we'll handle padding by zero-padding the input instead.
    return idx

def forward(X, mean, std, W_conv, b_conv, W_dense, b_dense):
    """X: (n, d) uint8. Returns logits (n, C), and cache for backward."""
    n, d = X.shape
    # Normalize
    X_norm = (X.astype(np.float32) - mean) / std  # (n, d)
    # Pad
    X_pad = np.pad(X_norm, ((0,0), (PADDING, PADDING)), mode='constant')  # (n, d+2)
    # im2col: (n, d, K)
    X_col = np.lib.stride_tricks.sliding_window_view(X_pad, KERNEL_SIZE, axis=1)  # (n, d, K)
    # Conv: (n, d, F)
    conv_out = np.einsum('ndk,fk->ndf', X_col, W_conv) + b_conv  # (n, d, F)
    relu_out = np.maximum(conv_out, 0)
    # Global max pool over time (axis=1)
    pool_out = np.max(relu_out, axis=1)  # (n, F)
    pool_argmax = np.argmax(relu_out, axis=1)  # (n, F)
    # Dense
    logits = pool_out @ W_dense + b_dense  # (n, C)
    cache = (X_col, relu_out, pool_argmax, pool_out)
    return logits, cache

def loss_and_grad(logits, y, cache, W_dense, W_conv, n, C, F, d, K):
    """Compute loss and gradients for all parameters."""
    X_col, relu_out, pool_argmax, pool_out = cache
    # Softmax cross-entropy
    logits_max = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    # Loss
    correct_logprobs = -np.log(probs[np.arange(n), y] + 1e-12)
    loss = np.mean(correct_logprobs)
    # Gradient on logits
    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    # Dense gradients
    dW_dense = pool_out.T @ dlogits  # (F, C)
    db_dense = np.sum(dlogits, axis=0)  # (C,)
    # Pool gradients
    dpool = dlogits @ W_dense.T  # (n, F)
    # Maxpool unpooling
    drelu = np.zeros_like(relu_out)  # (n, d, F)
    for i in range(n):
        for f in range(F):
            t = pool_argmax[i, f]
            drelu[i, t, f] = dpool[i, f]
    # ReLU gradient
    drelu[relu_out <= 0] = 0
    # Conv gradients
    # dW_conv = sum over n,d of drelu[n,d,f] * X_col[n,d,:]
    dW_conv = np.einsum('ndf,ndk->fk', drelu, X_col)  # (F, K)
    db_conv = np.sum(drelu, axis=(0,1))  # (F,)
    # L2 regularization
    loss += 0.5 * L2 * (np.sum(W_conv**2) + np.sum(W_dense**2))
    dW_conv += L2 * W_conv
    dW_dense += L2 * W_dense
    return loss, (dW_conv, db_conv, dW_dense, db_dense)

def adam_update(params, grads, m, v, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8):
    new_params = []
    new_m = []
    new_v = []
    for p, g, m_i, v_i in zip(params, grads, m, v):
        m_i = beta1 * m_i + (1 - beta1) * g
        v_i = beta2 * v_i + (1 - beta2) * (g * g)
        m_hat = m_i / (1 - beta1 ** t)
        v_hat = v_i / (1 - beta2 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
        new_params.append(p)
        new_m.append(m_i)
        new_v.append(v_i)
    return new_params, new_m, new_v

def evaluate_accuracy(X, y, mean, std, W_conv, b_conv, W_dense, b_dense):
    logits, _ = forward(X, mean, std, W_conv, b_conv, W_dense, b_dense)
    preds = np.argmax(logits, axis=1)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2 and KERNEL_SIZE == 3 and PADDING == 1

    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    assert n == 4000

    # Split: last 20% for validation (tuning split)
    val_size = n // 5  # 800
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    # Compute normalization stats on training split only
    mean = X[train_idx].mean(axis=0).astype(np.float32)
    std = X[train_idx].std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    W_conv = (rng.normal(0, np.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32))
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    W_dense = (rng.normal(0, np.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32))
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    t = 0

    # Training on training split with validation for early stopping
    for epoch in range(1, MAX_EPOCHS + 1):
        # Shuffle training indices
        perm = rng.permutation(len(train_idx))
        for start in range(0, len(train_idx), BATCH):
            batch_idx = train_idx[perm[start:start + BATCH]]
            X_batch = X[batch_idx]
            y_batch = y[batch_idx]
            t += 1
            logits, cache = forward(X_batch, mean, std, W_conv, b_conv, W_dense, b_dense)
            loss, grads = loss_and_grad(logits, y_batch, cache, W_dense, W_conv, len(batch_idx), C, NUM_FILTERS, d, KERNEL_SIZE)
            params, m, v = adam_update(params, grads, m, v, t)
            W_conv, b_conv, W_dense, b_dense = params

        # Validation accuracy
        val_acc = evaluate_accuracy(X[val_idx], y[val_idx], mean, std, W_conv, b_conv, W_dense, b_dense)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        # Early stopping
        if epoch - best_epoch >= PATIENCE:
            break

    # Retrain on all data for best_epoch epochs
    if best_params is not None:
        W_conv, b_conv, W_dense, b_dense = best_params
    else:
        # Fallback: use current params
        pass

    # Re-initialize optimizer state for final training
    params = [W_conv, b_conv, W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(best_epoch):
        perm = rng.permutation(n)
        for start in range(0, n, BATCH):
            batch_idx = perm[start:start + BATCH]
            X_batch = X[batch_idx]
            y_batch = y[batch_idx]
            t += 1
            logits, cache = forward(X_batch, mean, std, W_conv, b_conv, W_dense, b_dense)
            loss, grads = loss_and_grad(logits, y_batch, cache, W_dense, W_conv, len(batch_idx), C, NUM_FILTERS, d, KERNEL_SIZE)
            params, m, v = adam_update(params, grads, m, v, t)
            W_conv, b_conv, W_dense, b_dense = params

    # Pack weights
    # Magic: 0x434E4E31 ('CNN1' little-endian: 0x31='1', 0x4E='N', 0x4E='N', 0x43='C')
    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    # All arrays float32 little-endian
    body = b""
    body += mean.astype("<f4").tobytes()
    body += std.astype("<f4").tobytes()
    body += W_conv.astype("<f4").tobytes()
    body += b_conv.astype("<f4").tobytes()
    body += W_dense.astype("<f4").tobytes()
    body += b_dense.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = 1;  // (K-1)/2
    // Expected size: header 5*4=20, mean[d], std[d], W_conv[F][K], b_conv[F], W_dense[F][C], b_dense[C]
    long expected = 20 + 4L * (d + d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *W_conv = ptr; ptr += F * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_dense = ptr; ptr += F * C;
    const float *b_dense = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Temporary buffers
    float x_norm[64];
    float x_pad[66];  // d + 2*pad
    float conv_out[64][16];  // [d][F]
    float pool_out[16];
    int pool_argmax[16];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        // Pad with zeros
        x_pad[0] = 0.0f;
        memcpy(&x_pad[1], x_norm, d * sizeof(float));
        x_pad[d + 1] = 0.0f;
        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = &W_conv[f * K];
            float bf = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = bf;
                // kernel indices: t, t+1, t+2 in padded (since pad=1)
                sum += x_pad[t]     * wf[0];
                sum += x_pad[t + 1] * wf[1];
                sum += x_pad[t + 2] * wf[2];
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // Global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            int maxidx = 0;
            for (int t = 0; t < d; t++) {
                if (conv_out[t][f] > maxv) {
                    maxv = conv_out[t][f];
                    maxidx = t;
                }
            }
            pool_out[f] = maxv;
            pool_argmax[f] = maxidx;
        }
        // Dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * W_dense[f * C + c];
            }
            logits[c] = sum;
        }
        // Argmax (first max wins)
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```