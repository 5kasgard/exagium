```hypothesis
We propose a tiny 1D convolutional network with global max pooling (family "label-tinyconv"). The injected anomalies (spikes, level shifts, frequency changes) are local temporal patterns that a few learned filters can detect. Max pooling over time gives translation invariance. With only ~180 parameters, this model should surpass label-linear accuracy (0.9695) at lower CPU cost. If dev accuracy stays below 0.97, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
NUM_FILTERS = 8
KERNEL_SIZE = 3
BATCH = 64
LR = 1e-3
L2 = 1e-4
MAX_EPOCHS = 100
SEED = 1
VAL_SPLIT = 0.2  # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    # Split: first 80% train, last 20% validation
    val_size = int(n * VAL_SPLIT)
    train_size = n - val_size
    idx = np.arange(n)
    X_train, X_val = X_bytes[:train_size], X_bytes[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    # Per-position normalization on training set
    rng = np.random.default_rng(SEED)
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(X):
        return ((X.astype(np.float32) - mean) / std).astype(np.float32)

    X_train_n = normalize(X_train)
    X_val_n = normalize(X_val)

    # Initialize weights
    # Conv: [num_filters, kernel_size]
    W_conv = (rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # Linear: [num_filters, C]
    W_lin = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C))).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute patches for training set (im2col)
    def get_patches(X):
        # X: [B, d]
        B = X.shape[0]
        patches = np.zeros((B, d, KERNEL_SIZE), np.float32)
        for i in range(d):
            for k in range(KERNEL_SIZE):
                pos = i - 1 + k  # kernel centered at i, size 3 -> offsets -1,0,1
                if 0 <= pos < d:
                    patches[:, i, k] = X[:, pos]
        return patches  # [B, d, KERNEL_SIZE]

    train_patches = get_patches(X_train_n)
    val_patches = get_patches(X_val_n)

    def forward(patches, W_conv, b_conv, W_lin, b_lin):
        # Conv: [B, d, num_filters]
        conv_out = np.einsum('bdk,fk->bdf', patches, W_conv) + b_conv  # [B, d, F]
        relu_out = np.maximum(conv_out, 0)
        # Max pool over time (axis=1)
        max_vals = relu_out.max(axis=1)  # [B, F]
        argmax = relu_out.argmax(axis=1)  # [B, F]
        # Linear
        logits = max_vals @ W_lin + b_lin  # [B, C]
        return logits, relu_out, argmax, max_vals

    def loss_and_grad(X_batch, y_batch, patches_batch):
        nonlocal t
        B = X_batch.shape[0]
        logits, relu_out, argmax, max_vals = forward(patches_batch, W_conv, b_conv, W_lin, b_lin)
        # Softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # L2 regularization
        loss += L2 * (np.sum(W_conv**2) + np.sum(W_lin**2))

        # Backward
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        # Linear grads
        dW_lin = max_vals.T @ dlogits + 2 * L2 * W_lin
        db_lin = dlogits.sum(axis=0)

        # Max pool grads
        dmax_vals = dlogits @ W_lin.T  # [B, F]
        drelu_out = np.zeros_like(relu_out)
        for b in range(B):
            for f in range(NUM_FILTERS):
                drelu_out[b, argmax[b, f], f] = dmax_vals[b, f]

        # ReLU grads
        dconv_out = drelu_out * (relu_out > 0)

        # Conv grads
        dW_conv = np.einsum('bdf,bdk->fk', dconv_out, patches_batch) + 2 * L2 * W_conv
        db_conv = dconv_out.sum(axis=(0,1))

        grads = [dW_conv, db_conv, dW_lin, db_lin]
        return loss, grads

    best_val_loss = float('inf')
    best_epoch = 0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        # Shuffle training data
        perm = rng.permutation(train_size)
        epoch_loss = 0.0
        for s in range(0, train_size, BATCH):
            idx_batch = perm[s:s+BATCH]
            X_batch = X_train_n[idx_batch]
            y_batch = y_train[idx_batch]
            patches_batch = train_patches[idx_batch]
            loss, grads = loss_and_grad(X_batch, y_batch, patches_batch)
            epoch_loss += loss * len(idx_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        epoch_loss /= train_size

        # Validation
        val_logits, _, _, _ = forward(val_patches, W_conv, b_conv, W_lin, b_lin)
        val_logits -= val_logits.max(axis=1, keepdims=True)
        val_probs = np.exp(val_logits) / np.exp(val_logits).sum(axis=1, keepdims=True)
        val_loss = -np.log(val_probs[np.arange(val_size), y_val] + 1e-12).mean()
        val_loss += L2 * (np.sum(W_conv**2) + np.sum(W_lin**2))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_params = [p.copy() for p in params]

    # Retrain on full dataset for best_epoch+1 epochs
    # Re-initialize and train on all data
    W_conv = (rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    W_lin = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C))).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    full_patches = get_patches(normalize(X_bytes))

    for epoch in range(best_epoch + 1):
        perm = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = perm[s:s+BATCH]
            X_batch = X_bytes[idx_batch].astype(np.float32)
            # Normalize on the fly using training mean/std
            X_batch_n = (X_batch - mean) / std
            # Recompute patches for this batch (or use precomputed full_patches)
            patches_batch = full_patches[idx_batch]
            y_batch = y[idx_batch]
            _, grads = loss_and_grad(X_batch_n, y_batch, patches_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    W_conv, b_conv, W_lin, b_lin = params

    # Write weights.bin
    # Magic: 0x414E4F4D ('MONA' little-endian)
    # int32: d, num_filters, kernel_size, C
    # float32: mean[d], std[d], W_conv[num_filters, kernel_size], b_conv[num_filters], W_lin[num_filters, C], b_lin[C]
    magic = 0x414E4F4D
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_norm = (float *)malloc(d * sizeof(float));
    float *conv_out = (float *)malloc(d * F * sizeof(float));
    float *max_vals = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            in_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU, track max per filter
        for (int f = 0; f < F; f++) max_vals[f] = -INFINITY;
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - 1 + kk; // kernel centered, size 3 -> offsets -1,0,1
                    if (idx >= 0 && idx < d) {
                        sum += in_norm[idx] * W_conv[(long)f * K + kk];
                    }
                }
                float val = sum > 0.0f ? sum : 0.0f;
                conv_out[(long)t * F + f] = val;
                if (val > max_vals[f]) max_vals[f] = val;
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += max_vals[f] * W_lin[(long)f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(in_norm); free(conv_out); free(max_vals); free(logits);
    free(wbuf); free(x);
    return 0;
}
```