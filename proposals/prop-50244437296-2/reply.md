```hypothesis
Family: label-tcn (tiny 1D CNN). The anomalies (spike, level shift, frequency change) are local or global temporal patterns that a linear per-byte model cannot capture. A small causal convolution with global max pooling can detect these patterns with few parameters. If dev accuracy does not exceed label-linear, then the anomalies are not discriminative at the local convolutional scale or the model capacity is insufficient.
```

```python
import json
import math
import struct
import sys

import numpy as np

# hyperparameters
SEED = 1
NUM_FILTERS = 8
KERNEL_SIZE = 3
LR = 1e-3
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 15
L2 = 1e-5
VAL_SPLIT = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel_size):
    """x: (N, L) -> (N*L, kernel_size) with zero padding (same)."""
    N, L = x.shape
    pad = kernel_size // 2
    x_pad = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    cols = np.zeros((N * L, kernel_size), dtype=np.float32)
    for i in range(kernel_size):
        cols[:, i] = x_pad[:, i:i+L].ravel()
    return cols

def softmax_cross_entropy_grad(logits, y):
    """logits: (N, C), y: (N,) int. Returns gradient dL/dlogits (N, C)."""
    N = logits.shape[0]
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    # split: last 20% for validation
    val_size = int(N * VAL_SPLIT)
    train_idx = np.arange(N - val_size)
    val_idx = np.arange(N - val_size, N)

    # compute mean/std on training split
    X_train_raw = X[train_idx].astype(np.float32)
    X_val_raw = X[val_idx].astype(np.float32)
    mean = X_train_raw.mean(axis=0)
    std = X_train_raw.std(axis=0)
    std[std == 0] = 1.0

    X_train = (X_train_raw - mean) / std
    X_val = (X_val_raw - mean) / std
    y_train = y[train_idx]
    y_val = y[val_idx]

    # initialize weights
    # conv: (kernel_size, num_filters)
    W_conv = (rng.uniform(-1, 1, (KERNEL_SIZE, NUM_FILTERS)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)
    # dense: (num_filters, C)
    W_dense = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    b_dense = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(1, MAX_EPOCHS + 1):
        # shuffle training data
        perm = rng.permutation(len(train_idx))
        X_train_shuffled = X_train[perm]
        y_train_shuffled = y_train[perm]

        for s in range(0, len(train_idx), BATCH):
            xb = X_train_shuffled[s:s+BATCH]
            yb = y_train_shuffled[s:s+BATCH]
            n_batch = xb.shape[0]

            # forward
            # conv
            cols = im2col(xb, KERNEL_SIZE)  # (n_batch*d, KERNEL_SIZE)
            conv_out = cols @ W_conv + b_conv  # (n_batch*d, NUM_FILTERS)
            conv_out = conv_out.reshape(n_batch, d, NUM_FILTERS)
            relu_out = np.maximum(conv_out, 0)
            # global max pooling
            pooled = relu_out.max(axis=1)  # (n_batch, NUM_FILTERS)
            # dense
            logits = pooled @ W_dense + b_dense  # (n_batch, C)

            # loss gradient
            dlogits = softmax_cross_entropy_grad(logits, yb)

            # backward
            # dense
            dW_dense = pooled.T @ dlogits + L2 * W_dense
            db_dense = dlogits.sum(axis=0)
            dpooled = dlogits @ W_dense.T  # (n_batch, NUM_FILTERS)

            # max pooling: route gradient to max positions
            max_mask = (relu_out == pooled[:, None, :])  # (n_batch, d, NUM_FILTERS)
            # if multiple max, distribute equally (but first max wins in inference, so we can just pick first)
            # For simplicity, we use the first max per channel per sample.
            drelu = np.zeros_like(relu_out)
            for i in range(n_batch):
                for f in range(NUM_FILTERS):
                    max_pos = np.argmax(relu_out[i, :, f])
                    drelu[i, max_pos, f] = dpooled[i, f]

            # ReLU
            dconv = drelu * (conv_out > 0)

            # conv
            dconv_flat = dconv.reshape(n_batch * d, NUM_FILTERS)
            dW_conv = cols.T @ dconv_flat + L2 * W_conv
            db_conv = dconv_flat.sum(axis=0)

            grads = [dW_conv, db_conv, dW_dense, db_dense]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        cols_val = im2col(X_val, KERNEL_SIZE)
        conv_val = cols_val @ W_conv + b_conv
        conv_val = conv_val.reshape(len(val_idx), d, NUM_FILTERS)
        relu_val = np.maximum(conv_val, 0)
        pooled_val = relu_val.max(axis=1)
        logits_val = pooled_val @ W_dense + b_dense
        preds = logits_val.argmax(axis=1)
        val_acc = (preds == y_val).mean()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break

    print(f"Best epoch: {best_epoch}, val acc: {best_val_acc:.4f}", file=sys.stderr)

    # retrain on full dataset for best_epoch epochs
    X_full = X.astype(np.float32)
    mean_full = X_full.mean(axis=0)
    std_full = X_full.std(axis=0)
    std_full[std_full == 0] = 1.0
    X_full = (X_full - mean_full) / std_full
    y_full = y

    # reinitialize with best_params? We'll continue from best_params but train on full data for best_epoch epochs.
    # However, the contract says "choose them on the card's tuning split only, then train on all of train".
    # So we should train on all data using the chosen hyperparameters (including number of epochs).
    # We'll reset Adam state and train for best_epoch epochs on full data.
    params = [p.copy() for p in best_params]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(1, best_epoch + 1):
        perm = rng.permutation(N)
        X_shuf = X_full[perm]
        y_shuf = y_full[perm]
        for s in range(0, N, BATCH):
            xb = X_shuf[s:s+BATCH]
            yb = y_shuf[s:s+BATCH]
            n_batch = xb.shape[0]

            cols = im2col(xb, KERNEL_SIZE)
            conv_out = cols @ params[0] + params[1]
            conv_out = conv_out.reshape(n_batch, d, NUM_FILTERS)
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.max(axis=1)
            logits = pooled @ params[2] + params[3]

            dlogits = softmax_cross_entropy_grad(logits, yb)

            dW_dense = pooled.T @ dlogits + L2 * params[2]
            db_dense = dlogits.sum(axis=0)
            dpooled = dlogits @ params[2].T

            drelu = np.zeros_like(relu_out)
            for i in range(n_batch):
                for f in range(NUM_FILTERS):
                    max_pos = np.argmax(relu_out[i, :, f])
                    drelu[i, max_pos, f] = dpooled[i, f]

            dconv = drelu * (conv_out > 0)
            dconv_flat = dconv.reshape(n_batch * d, NUM_FILTERS)
            dW_conv = cols.T @ dconv_flat + L2 * params[0]
            db_conv = dconv_flat.sum(axis=0)

            grads = [dW_conv, db_conv, dW_dense, db_dense]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, C, NUM_FILTERS, KERNEL_SIZE)
    # mean, std, conv_w, conv_b, dense_w, dense_b
    body = (mean_full.astype("<f4").tobytes() +
            std_full.astype("<f4").tobytes() +
            params[0].astype("<f4").tobytes() +  # W_conv (KERNEL_SIZE, NUM_FILTERS)
            params[1].astype("<f4").tobytes() +  # b_conv
            params[2].astype("<f4").tobytes() +  # W_dense (NUM_FILTERS, C)
            params[3].astype("<f4").tobytes())   # b_dense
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54434E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], num_filters = hd[3], kernel_size = hd[4];
    if (d != 64 || C != 2 || num_filters != 8 || kernel_size != 3) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 20 + 4L * (d + d + kernel_size * num_filters + num_filters + num_filters * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *W_conv = ptr; ptr += kernel_size * num_filters;
    const float *b_conv = ptr; ptr += num_filters;
    const float *W_dense = ptr; ptr += num_filters * C;
    const float *b_dense = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = (float *)malloc(d * sizeof(float));
    float *conv_out = (float *)malloc(d * num_filters * sizeof(float));
    float *pooled = (float *)malloc(num_filters * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            float s = std[j];
            xnorm[j] = (xi[j] - mean[j]) / (s != 0.0f ? s : 1.0f);
        }

        // conv1d with padding=1 (same)
        int pad = kernel_size / 2;
        for (int f = 0; f < num_filters; f++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) {
                        sum += xnorm[idx] * W_conv[kk * num_filters + f];
                    }
                }
                conv_out[t * num_filters + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // global max pooling
        for (int f = 0; f < num_filters; f++) {
            float maxv = conv_out[f]; // t=0
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * num_filters + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pooled[f] * W_dense[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```