```hypothesis
Family: label-tinycnn — a tiny 1D CNN with per-position z-score normalization, 8 filters of kernel size 5, ReLU, global max pooling, and a linear head.
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a small convolutional layer can detect them better than a linear model on raw samples while staying extremely fast and small.
Failure signal: If dev accuracy does not exceed label-linear by at least 1 percentage point, the extra complexity is not justified.
```

```python
"""Tiny 1D CNN for fixed-size byte-label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: per-feature z-score -> Conv1D(8 filters, kernel=5, valid) -> ReLU -> GlobalMaxPool -> Dense(2).
Exported as: magic 0x54434E31, d, F, K, C; float32 mean[d], std[d]; conv_W[F*K], conv_b[F]; dense_W[F*C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
FILTERS, KERNEL = 8, 5
VALID_SPLIT = 0.2  # last 20% for validation (not used for early stop, but for possible tuning)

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
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    # Split: last 20% validation (file order)
    val_n = int(n * VALID_SPLIT)
    train_n = n - val_n
    X_train, y_train = X[:train_n], y[:train_n]
    X_val, y_val = X[train_n:], y[train_n:]

    # Per-feature z-score on training set
    mu = X_train.mean(axis=0).astype(np.float32)
    sd = X_train.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    def normalize(X):
        return ((X.astype(np.float32) - mu) / sd)

    Z_train = normalize(X_train)
    Z_val = normalize(X_val)

    # Dimensions
    conv_out_len = d - KERNEL + 1  # 60

    rng = np.random.default_rng(SEED)
    # He initialization for conv
    conv_W = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL))).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    # Dense: input FILTERS, output C
    dense_W = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, dense_W, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Z):
        # Z: (batch, d)
        batch = Z.shape[0]
        # Conv: (batch, FILTERS, conv_out_len)
        conv_out = np.zeros((batch, FILTERS, conv_out_len), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                conv_out[:, f, :] += Z[:, k:k+conv_out_len] * conv_W[f, k]
            conv_out[:, f, :] += conv_b[f]
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pool
        pool_out = relu_out.max(axis=2)  # (batch, FILTERS)
        # Dense
        logits = pool_out @ dense_W + dense_b  # (batch, C)
        return conv_out, relu_out, pool_out, logits

    def loss_grad(logits, y_batch):
        # Softmax cross-entropy gradient
        batch = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(batch), y_batch] -= 1.0
        return probs / batch  # (batch, C)

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s+BATCH]
            Z_batch = Z_train[idx]
            y_batch = y_train[idx]

            conv_out, relu_out, pool_out, logits = forward(Z_batch)
            d_logits = loss_grad(logits, y_batch)

            # Dense grads
            d_dense_W = pool_out.T @ d_logits + L2 * dense_W
            d_dense_b = d_logits.sum(axis=0)

            # Pool grads (max pool)
            d_pool = d_logits @ dense_W.T  # (batch, FILTERS)
            # Route to argmax positions
            d_relu = np.zeros_like(relu_out)
            argmax = relu_out.argmax(axis=2)  # (batch, FILTERS)
            for b in range(Z_batch.shape[0]):
                for f in range(FILTERS):
                    d_relu[b, f, argmax[b, f]] = d_pool[b, f]

            # ReLU grad
            d_conv = d_relu * (conv_out > 0)

            # Conv grads
            d_conv_W = np.zeros_like(conv_W)
            d_conv_b = np.zeros_like(conv_b)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    d_conv_W[f, k] = (Z_batch[:, k:k+conv_out_len] * d_conv[:, f, :]).sum()
                d_conv_b[f] = d_conv[:, f, :].sum()
            d_conv_W += L2 * conv_W

            grads = [d_conv_W, d_conv_b, d_dense_W, d_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    body = (mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes() +
            conv_W.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            dense_W.astype("<f4").tobytes() +
            dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Tiny 1D CNN inference: ./infer weights.bin in.rec N
 * Each input record: d bytes. Output: 1 byte class (argmax). */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int conv_out_len = d - K + 1;
    size_t expected = 20
        + (size_t)d * 4 * 2          /* mean, std */
        + (size_t)F * K * 4          /* conv_W */
        + (size_t)F * 4              /* conv_b */
        + (size_t)F * C * 4          /* dense_W */
        + (size_t)C * 4;             /* dense_b */
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (size_t)F * K;
    const float *dense_W = conv_b + F;
    const float *dense_b = dense_W + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc((size_t)F * conv_out_len * sizeof(float));
    float *pool_out = malloc((size_t)F * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Normalize */
        float normalized[64];  /* d <= 64 per card */
        for (int j = 0; j < d; j++) {
            normalized[j] = (xi[j] - mean[j]) / std[j];
        }

        /* Conv + ReLU */
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int p = 0; p < conv_out_len; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += normalized[p + kk] * conv_W[f * K + kk];
                }
                float relu = sum > 0 ? sum : 0;
                if (relu > max_val) max_val = relu;
            }
            pool_out[f] = max_val;
        }

        /* Dense */
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * dense_W[f * C + c];
            }
            logits[c] = sum;
        }

        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```