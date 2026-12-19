```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 5, global average pooling, 2-class dense) captures local temporal patterns (spikes, level shifts, frequency changes) with weight sharing across the 64-sample window. Only 66 parameters, so it trains fast, generalizes well, and inference is a few thousand FLOPs. If dev accuracy does not exceed label-linear or inference cost exceeds ~5k instructions/item, the approach fails.
```

```python
"""label-cnn1d: tiny 1D CNN for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input (64,1) -> Conv1D(8 filters, kernel=5, pad=2, ReLU) -> GlobalAvgPool -> Dense(2) -> logits.
Exported weights: magic 0x434E4E31, int32: d=64, C=1, F=8, K=5, num_classes=2; float32: conv_w[F][K][C], conv_b[F], dense_w[F][num_classes], dense_b[num_classes]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 50
FILTERS = 8
KERNEL = 5
PAD = 2  # (KERNEL-1)//2
NUM_CLASSES = 2
IN_LEN = 64
IN_CH = 1

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):
    # x: uint8 array, convert to float32 in [-1, 1]
    return (x.astype(np.float32) - 127.5) / 127.5

def conv1d_forward(x, w, b):
    # x: (N, L, C), w: (F, K, C), b: (F,)
    N, L, C = x.shape
    F, K, _ = w.shape
    out_len = L  # padding keeps length
    out = np.zeros((N, out_len, F), dtype=np.float32)
    for f in range(F):
        for i in range(out_len):
            start = i - PAD
            total = b[f]
            for k in range(K):
                idx = start + k
                if 0 <= idx < L:
                    total += np.dot(x[:, idx, :], w[f, k, :])
            out[:, i, f] = total
    return out

def relu(x):
    return np.maximum(x, 0, dtype=np.float32)

def global_avg_pool(x):
    # x: (N, L, F) -> (N, F)
    return x.mean(axis=1)

def dense_forward(x, w, b):
    # x: (N, F), w: (F, C), b: (C,)
    return x @ w + b

def softmax_cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,) int
    N = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N  # dL/dlogits

def conv1d_backward(x, d_out, w):
    # x: (N, L, C), d_out: (N, L, F), w: (F, K, C)
    N, L, C = x.shape
    F, K, _ = w.shape
    dw = np.zeros_like(w)
    db = np.zeros(F, dtype=np.float32)
    dx = np.zeros_like(x)
    for f in range(F):
        db[f] = d_out[:, :, f].sum()
        for k in range(K):
            for c in range(C):
                grad = 0.0
                for i in range(L):
                    idx = i - PAD + k
                    if 0 <= idx < L:
                        grad += np.dot(d_out[:, i, f], x[:, idx, c])
                dw[f, k, c] = grad
    # dx
    for n in range(N):
        for i in range(L):
            for f in range(F):
                val = d_out[n, i, f]
                if val == 0:
                    continue
                for k in range(K):
                    idx = i - PAD + k
                    if 0 <= idx < L:
                        dx[n, idx, :] += val * w[f, k, :]
    return dx, dw, db

def dense_backward(x, d_out, w):
    # x: (N, F), d_out: (N, C), w: (F, C)
    dw = x.T @ d_out
    db = d_out.sum(axis=0)
    dx = d_out @ w.T
    return dx, dw, db

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == IN_LEN
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, IN_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]
    X = normalize(X_bytes)[:, :, None]  # (N, 64, 1)

    # Initialize parameters
    conv_w = rng.normal(0, math.sqrt(2.0 / (KERNEL * IN_CH)), (FILTERS, KERNEL, IN_CH)).astype(np.float32)
    conv_b = np.zeros(FILTERS, dtype=np.float32)
    dense_w = rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, NUM_CLASSES)).astype(np.float32)
    dense_b = np.zeros(NUM_CLASSES, dtype=np.float32)

    # Adam state
    params = [conv_w, conv_b, dense_w, dense_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]

            # Forward
            conv_out = conv1d_forward(x_batch, conv_w, conv_b)
            relu_out = relu(conv_out)
            pool_out = global_avg_pool(relu_out)
            logits = dense_forward(pool_out, dense_w, dense_b)

            # Loss gradient
            d_logits = softmax_cross_entropy_grad(logits, y_batch)

            # Backward
            d_pool, d_dense_w, d_dense_b = dense_backward(pool_out, d_logits, dense_w)
            d_relu = np.repeat(d_pool[:, None, :], IN_LEN, axis=1)  # (N, L, F)
            d_relu[relu_out <= 0] = 0.0
            d_conv, d_conv_w, d_conv_b = conv1d_backward(x_batch, d_relu, conv_w)

            # Add L2 regularization gradients
            d_conv_w += L2 * conv_w
            d_dense_w += L2 * dense_w

            grads = [d_conv_w, d_conv_b, d_dense_w, d_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<5i", magic, IN_LEN, IN_CH, FILTERS, KERNEL, NUM_CLASSES)
    # Note: we pack as flat float32 arrays in order: conv_w, conv_b, dense_w, dense_b
    weight_bytes = (
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        dense_w.astype("<f4").tobytes() +
        dense_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + weight_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: magic 0x434E4E31, int32 d=64, C=1, F=8, K=5, num_classes=2;
 * float32 conv_w[F][K][C], conv_b[F], dense_w[F][num_classes], dense_b[num_classes]. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4], num_classes = hd[5];
    if (d != 64 || C != 1 || F != 8 || K != 5 || num_classes != 2) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }
    long expected = 24 + 4L * (F * K * C + F + F * num_classes + num_classes);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *conv_w = (float *)(wb + 24);
    float *conv_b = conv_w + F * K * C;
    float *dense_w = conv_b + F;
    float *dense_b = dense_w + F * num_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * num_classes);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1, 1]
        float in[64];
        for (int j = 0; j < d; j++) in[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1D with padding=2, stride=1
        for (int f = 0; f < F; f++) {
            conv_b[f]; // bias added later
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - 2 + kk; // PAD=2
                    if (idx >= 0 && idx < d) {
                        sum += in[idx] * conv_w[(f * K + kk) * C]; // C=1
                    }
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pool_out[f] = sum / d;
        }

        // Dense
        for (int c = 0; c < num_classes; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * dense_w[f * num_classes + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(wb);
    if (x) free(x);
    free(conv_out);
    free(pool_out);
    free(logits);
    return 0;
}
```