```hypothesis
A shallow 1D CNN with 8 filters of kernel size 5, ReLU, global max pooling, and a 2-class linear head. The anomalies (spike, level shift, frequency change) create local or global pattern changes that convolution + max pooling can capture better than per-position linear models. The model is tiny (~200 params) so inference stays fast. If dev accuracy does not exceed ~0.97, the architecture is insufficient for this task.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
N_FILTERS = 8
KERNEL_SIZE = 5
PADDING = 2
HIDDEN = N_FILTERS  # after global max pooling
CLASSES = 2
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
VAL_SPLIT = 0.2  # last 20% for tuning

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
    n, d = X_bytes.shape
    assert d == 64 and CLASSES == card["classes"]

    rng = np.random.default_rng(SEED)

    # Split for validation (last 20%)
    val_sz = int(n * VAL_SPLIT)
    train_sz = n - val_sz
    idx = np.arange(n)
    # No shuffling, use file order as per card
    train_idx, val_idx = idx[:train_sz], idx[train_sz:]

    # Normalization on training split
    X_train = X_bytes[train_idx].astype(np.float32)
    X_val = X_bytes[val_idx].astype(np.float32)
    y_train = y[train_idx]
    y_val = y[val_idx]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-6
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    # Initialize parameters
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (N_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    W_dense = rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, CLASSES)).astype(np.float32)
    b_dense = np.zeros(CLASSES, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X, training=True):
        N = X.shape[0]
        # Pad
        X_pad = np.pad(X, ((0,0),(PADDING,PADDING)), mode='constant')
        # Conv
        conv_out = np.zeros((N, N_FILTERS, d), np.float32)
        for f in range(N_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, f, :] += X_pad[:, k:k+d] * W_conv[f, k]
            conv_out[:, f, :] += b_conv[f]
        # ReLU
        h = np.maximum(conv_out, 0)
        # Global max pooling
        pooled = np.max(h, axis=2)
        # Dense
        logits = pooled @ W_dense + b_dense
        return logits, h, pooled

    def loss_and_grad(X, y):
        N = X.shape[0]
        logits, h, pooled = forward(X)
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
        # Gradient
        dlogits = probs
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= N
        # Dense grad
        dW_dense = pooled.T @ dlogits + L2 * W_dense
        db_dense = dlogits.sum(axis=0)
        # Pooled grad
        dpooled = dlogits @ W_dense.T
        # Max pool grad: route to argmax positions
        dh = np.zeros_like(h)
        argmax = np.argmax(h, axis=2)  # (N, N_FILTERS)
        for i in range(N):
            for f in range(N_FILTERS):
                dh[i, f, argmax[i, f]] = dpooled[i, f]
        # ReLU grad
        dh[h <= 0] = 0
        # Conv grad
        dW_conv = np.zeros_like(W_conv)
        db_conv = np.zeros_like(b_conv)
        X_pad = np.pad(X, ((0,0),(PADDING,PADDING)), mode='constant')
        for f in range(N_FILTERS):
            for k in range(KERNEL_SIZE):
                dW_conv[f, k] = np.sum(dh[:, f, :] * X_pad[:, k:k+d]) + L2 * W_conv[f, k]
            db_conv[f] = np.sum(dh[:, f, :])
        return loss, [dW_conv, db_conv, dW_dense, db_dense]

    best_val_acc = -1
    best_epoch = 0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        # Shuffle training data
        perm = rng.permutation(train_sz)
        for s in range(0, train_sz, BATCH):
            idx_batch = perm[s:s+BATCH]
            X_batch = X_train[idx_batch]
            y_batch = y_train[idx_batch]
            loss, grads = loss_and_grad(X_batch, y_batch)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation
        logits_val, _, _ = forward(X_val)
        pred_val = logits_val.argmax(axis=1)
        val_acc = (pred_val == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        if epoch - best_epoch > 10:  # early stop
            break

    # Retrain on all data for best_epoch+1 epochs
    # Recompute normalization on all data
    mean_all = X_bytes.mean(axis=0).astype(np.float32)
    std_all = X_bytes.std(axis=0).astype(np.float32) + 1e-6
    X_all = ((X_bytes.astype(np.float32) - mean_all) / std_all)

    # Reinitialize and train for best_epoch+1 epochs
    W_conv, b_conv, W_dense, b_dense = [p.copy() for p in best_params]
    params = [W_conv, b_conv, W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(best_epoch + 1):
        perm = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = perm[s:s+BATCH]
            X_batch = X_all[idx_batch]
            y_batch = y[idx_batch]
            loss, grads = loss_and_grad(X_batch, y_batch)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Format: magic, version, d, n_filters, kernel_size, then floats
    magic = 0x414E4F4D  # "ANOM"
    version = 1
    header = struct.pack("<5I", magic, version, d, N_FILTERS, KERNEL_SIZE)
    # Flatten all floats in order
    floats = []
    floats.extend(mean_all)
    floats.extend(std_all)
    floats.extend(W_conv.ravel())
    floats.extend(b_conv)
    floats.extend(W_dense.ravel())
    floats.extend(b_dense)
    float_bytes = np.array(floats, dtype=np.float32).tobytes()
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(float_bytes)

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
    unsigned char *wdata = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wdata;
    if (hd[0] != 0x414E4F4D || hd[1] != 1) { fprintf(stderr, "bad weights magic/version\n"); return 3; }
    int d = hd[2], n_filters = hd[3], kernel_size = hd[4];
    if (d != 64 || n_filters != 8 || kernel_size != 5) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int padding = 2;
    int padded_len = d + 2 * padding;  // 68
    // Floats start after 5 uint32 = 20 bytes
    float *floats = (float *)(wdata + 20);
    long expected_floats = 2*d + n_filters*kernel_size + n_filters + n_filters*2 + 2;
    if (nw != 20 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = floats;
    float *std = floats + d;
    float *W_conv = floats + 2*d;
    float *b_conv = W_conv + n_filters * kernel_size;
    float *W_dense = b_conv + n_filters;
    float *b_dense = W_dense + n_filters * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *padded = malloc(padded_len * sizeof(float));
    float *conv_out = malloc(n_filters * d * sizeof(float));
    float *pooled = malloc(n_filters * sizeof(float));
    float *logits = malloc(2 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize and pad
        for (int j = 0; j < d; j++) {
            padded[j + padding] = (xi[j] - mean[j]) / std[j];
        }
        for (int j = 0; j < padding; j++) {
            padded[j] = 0.0f;
            padded[padded_len - 1 - j] = 0.0f;
        }
        // Convolution + ReLU
        for (int f = 0; f < n_filters; f++) {
            float *out_f = conv_out + f * d;
            for (int t = 0; t < d; t++) out_f[t] = b_conv[f];
            for (int kk = 0; kk < kernel_size; kk++) {
                float w = W_conv[f * kernel_size + kk];
                for (int t = 0; t < d; t++) {
                    out_f[t] += padded[t + kk] * w;
                }
            }
            // ReLU in place
            for (int t = 0; t < d; t++) if (out_f[t] < 0) out_f[t] = 0.0f;
        }
        // Global max pooling
        for (int f = 0; f < n_filters; f++) {
            float maxv = conv_out[f * d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[f * d + t];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }
        // Dense
        for (int c = 0; c < 2; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < n_filters; f++) {
                sum += pooled[f] * W_dense[f * 2 + c];
            }
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```