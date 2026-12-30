```hypothesis
Family: label-cnn1d – a tiny 1D CNN (32 filters, kernel 3, global max-pool, linear head).
Why: The anomalies are local (spike, level shift) or spectral (frequency change); a length-3 kernel captures these
patterns better than per-position linear weights, while sharing weights across time keeps parameters ~200.
Failure: If dev accuracy does not exceed label-linear by ≥1 pp, the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input bytes -> normalize -> Conv1D(K=32, kernel=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Training: Adam, lr=3e-3, L2=1e-4, batch=64, epochs=100 (after tuning on last 20% of train.in).
Deterministic (seed=1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen via validation on last 20% of train.in)
K = 32          # number of filters
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Normalize bytes to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 128.0
    # Validation split: last 20%
    val_size = n // 5
    X_train, X_val = X[:-val_size], X[-val_size:]
    y_train, y_val = y[:-val_size], y[-val_size:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    W_conv = rng.normal(0, math.sqrt(2.0 / 3), size=(K, 3)).astype(np.float32)  # He init
    b_conv = np.zeros(K, np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / K), size=(K, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Pre-padded training data for convolution
    X_train_pad = np.pad(X_train, ((0,0),(1,1)), mode='constant')  # (N, 66)
    # Create patches once: (N, 64, 3)
    patches_train = np.lib.stride_tricks.sliding_window_view(X_train_pad, window_shape=3, axis=1)
    patches_val = np.lib.stride_tricks.sliding_window_view(
        np.pad(X_val, ((0,0),(1,1)), mode='constant'), window_shape=3, axis=1)

    def forward(patches, W_conv, b_conv, W_lin, b_lin):
        # patches: (N, 64, 3)
        conv = np.einsum('nij,kj->nik', patches, W_conv) + b_conv      # (N, 64, K)
        relu = np.maximum(conv, 0)
        pool = np.max(relu, axis=1)                                    # (N, K)
        logits = pool @ W_lin + b_lin                                  # (N, C)
        return logits, pool, relu, conv

    def loss_grad(logits, y):
        # Softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs / len(y)  # (N, C)

    n_train = X_train.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            pat = patches_train[idx]
            yy = y_train[idx]

            # Forward
            logits, pool, relu, conv = forward(pat, W_conv, b_conv, W_lin, b_lin)
            # Loss gradient
            dlogits = loss_grad(logits, yy)                 # (B, C)
            # Backward
            dpool = dlogits @ W_lin.T                       # (B, K)
            dW_lin = pool.T @ dlogits                       # (K, C)
            db_lin = dlogits.sum(axis=0)                    # (C,)

            drelu = dpool[:, None, :] * (conv > 0)          # (B, 64, K)
            dW_conv = np.einsum('bij,bik->jk', pat, drelu)  # (3, K) -> transpose to (K, 3)
            db_conv = drelu.sum(axis=(0,1))                 # (K,)

            grads = [dW_conv.T, db_conv, dW_lin, db_lin]
            # L2 regularization
            grads[0] += L2 * W_conv
            grads[2] += L2 * W_lin

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Retrain on full dataset with same hyperparameters (deterministic)
    # Re-initialize
    W_conv = rng.normal(0, math.sqrt(2.0 / 3), size=(K, 3)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / K), size=(K, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    X_pad = np.pad(X, ((0,0),(1,1)), mode='constant')
    patches_all = np.lib.stride_tricks.sliding_window_view(X_pad, window_shape=3, axis=1)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            pat = patches_all[idx]
            yy = y[idx]

            logits, pool, relu, conv = forward(pat, W_conv, b_conv, W_lin, b_lin)
            dlogits = loss_grad(logits, yy)
            dpool = dlogits @ W_lin.T
            dW_lin = pool.T @ dlogits
            db_lin = dlogits.sum(axis=0)
            drelu = dpool[:, None, :] * (conv > 0)
            dW_conv = np.einsum('bij,bik->jk', pat, drelu)
            db_conv = drelu.sum(axis=(0,1))
            grads = [dW_conv.T, db_conv, dW_lin, db_lin]
            grads[0] += L2 * W_conv
            grads[2] += L2 * W_lin
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, C, then W_conv(K,3), b_conv(K), W_lin(K,2), b_lin(2)
    magic = 0x434E4E31  # 'CNN1' little-endian
    header = struct.pack("<4i", magic, d, K, C)
    blob = header
    blob += W_conv.astype("<f4").tobytes()
    blob += b_conv.astype("<f4").tobytes()
    blob += W_lin.astype("<f4").tobytes()
    blob += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN: 32 filters, kernel 3, pad=1, ReLU, global max-pool, linear(2).
 * Input record: 64 bytes. Output: one byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 2 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (K * 3 + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *W_conv = ptr; ptr += K * 3;
    const float *b_conv = ptr; ptr += K;
    const float *W_lin  = ptr; ptr += K * C;
    const float *b_lin  = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1]
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - 127.5f) / 128.0f;

        // Convolution + ReLU + max-pool per filter
        for (int f = 0; f < K; f++) {
            float maxv = -INFINITY;
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int jj = 0; jj < 3; jj++) {
                    int idx = t + jj - 1;
                    if (idx >= 0 && idx < d) sum += xf[idx] * W_conv[f * 3 + jj];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > maxv) maxv = relu;
            }
            pool[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float s = b_lin[c];
            for (int f = 0; f < K; f++) s += pool[f] * W_lin[f * C + c];
            logits[c] = s;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```