```hypothesis
Family: label-cnn1d (1D CNN with 8 filters of kernel 3, global max pooling, dense to 2 classes).
Why: Anomalies (spikes, level shifts, frequency changes) are local or global temporal patterns that convolution can capture better than a linear model on raw bytes. The model is tiny (~50 params, 220-byte weights) and fast (O(1) per item).
Failure: If dev accuracy does not exceed label-linear by ≥1% or inference cost exceeds 2× label-linear.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
FILTERS = 8
KERNEL = 3
CLASSES = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64
    X = dequantize(X_bytes)

    # Validation split (last 20% of train.in)
    val_size = n // 5
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    rng = np.random.default_rng(SEED)

    def init_params():
        W_conv = rng.normal(0, np.sqrt(2.0 / KERNEL), (FILTERS, KERNEL)).astype(np.float32)
        b_conv = np.zeros(FILTERS, np.float32)
        W_dense = rng.normal(0, np.sqrt(2.0 / FILTERS), (FILTERS, CLASSES)).astype(np.float32)
        b_dense = np.zeros(CLASSES, np.float32)
        return [W_conv, b_conv, W_dense, b_dense]

    params = init_params()
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch):
        b = X_batch.shape[0]
        col = np.lib.stride_tricks.sliding_window_view(X_batch, KERNEL, axis=1)  # (b, 62, 3)
        conv_out = col @ params[0].T + params[1]  # (b, 62, F)
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.max(axis=1)  # (b, F)
        logits = pool_out @ params[2] + params[3]  # (b, C)
        return logits, pool_out, relu_out, col

    def loss_grad(logits, y_batch):
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_batch)), y_batch] -= 1.0
        return probs / len(y_batch)

    # Train on validation split for monitoring (no early stopping, just fixed epochs)
    for epoch in range(EPOCHS):
        order = rng.permutation(len(train_X))
        for s in range(0, len(train_X), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = train_X[idx], train_y[idx]
            logits, pool_out, relu_out, col = forward(xb)
            g = loss_grad(logits, yb)
            # Dense grad
            dW_dense = pool_out.T @ g + L2 * params[2]
            db_dense = g.sum(axis=0)
            # Pool grad
            g_pool = g @ params[2].T
            # ReLU grad
            g_relu = g_pool[:, None, :] * (relu_out > 0)
            # Conv grad
            dW_conv = np.einsum('bij,bik->jk', col, g_relu) + L2 * params[0]
            db_conv = g_relu.sum(axis=(0,1))
            grads = [dW_conv, db_conv, dW_dense, db_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_logits, _, _, _ = forward(val_X)
        val_acc = (val_logits.argmax(axis=1) == val_y).mean()
        print(f"epoch {epoch+1} val_acc {val_acc:.4f}")

    # Retrain on full dataset
    print("Retraining on full dataset...")
    params = init_params()
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pool_out, relu_out, col = forward(xb)
            g = loss_grad(logits, yb)
            dW_dense = pool_out.T @ g + L2 * params[2]
            db_dense = g.sum(axis=0)
            g_pool = g @ params[2].T
            g_relu = g_pool[:, None, :] * (relu_out > 0)
            dW_conv = np.einsum('bij,bik->jk', col, g_relu) + L2 * params[0]
            db_conv = g_relu.sum(axis=(0,1))
            grads = [dW_conv, db_conv, dW_dense, db_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin: magic, d, C, F, K; then W_conv, b_conv, W_dense, b_dense (all float32 LE)
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, CLASSES, FILTERS, KERNEL)
    out += params[0].astype("<f4").tobytes()
    out += params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes()
    out += params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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

static float dequant_table[256];
static void init_dequant_table() {
    for (int i = 0; i < 256; i++) {
        dequant_table[i] = (i * 8.0f / 255.0f) - 4.0f;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) {
        fprintf(stderr, "unexpected dimensions: d=%d C=%d F=%d K=%d\n", d, C, F, K);
        return 3;
    }
    long expected_floats = (long)F * K + F + (long)F * C + C;
    long expected_bytes = 20 + expected_floats * 4;
    if (nw != expected_bytes) {
        fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected_bytes);
        return 3;
    }
    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)F * K;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    init_dequant_table();
    float input_f[64];
    float dense_in[8];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            input_f[j] = dequant_table[xi[j]];
        }
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p <= d - K; p++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += input_f[p + kk] * W_conv[(long)f * K + kk];
                }
                if (sum > maxv) maxv = sum;
            }
            if (maxv < 0.0f) maxv = 0.0f;
            dense_in[f] = maxv;
        }
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) {
                sum += dense_in[f] * W_dense[(long)f * C + c];
            }
            logits[c] = sum;
        }
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```