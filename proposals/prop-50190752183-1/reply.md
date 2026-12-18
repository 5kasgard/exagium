```hypothesis
We propose a 1D CNN with shared byte embeddings (family label-cnn1d). The model learns a 8-d embedding per byte value, applies 16 filters of width 3 over the 64-step sequence (valid convolution), ReLU, global max-pooling, and a linear classifier. Weight sharing across time captures local temporal patterns (spikes, level shifts, frequency changes) that a per-position linear model misses, while staying tiny (~3k parameters) for fast inference. If it does not beat label-linear, the anomalies may be too global for a width-3 kernel or the training set too small to learn useful filters.
```

```python
"""label-cnn1d: 1D CNN with shared embeddings for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: embedding(256,D) -> Conv1d(K, kernel=3, valid) -> ReLU -> GlobalMaxPool -> Linear(C).
Exported as: magic, d, D, K, C, kernel; then float32 arrays: emb[256*D], W[K*D*kernel], b[K], W_out[K*C], b_out[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, last 20% of train.in)
D = 8          # embedding dimension
K = 16         # number of filters
KERNEL = 3     # filter width
C = 2          # classes (from card)
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SEED = 1
MAGIC = 0x434E4E31  # 'CNN1' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel):  # x: (B, L, D) -> (B, L-kernel+1, kernel*D)
    B, L, D = x.shape
    out_len = L - kernel + 1
    col = np.lib.stride_tricks.sliding_window_view(x, (kernel, D), axis=(1, 2))
    return col.reshape(B, out_len, kernel * D)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: (256, D)
    scale_emb = math.sqrt(6.0 / (256 + D))
    emb = rng.uniform(-scale_emb, scale_emb, (256, D)).astype(np.float32)

    # Conv filters: (K, D, KERNEL) -> flatten to (K, D*KERNEL)
    scale_w = math.sqrt(6.0 / (D * KERNEL + K))
    W = rng.uniform(-scale_w, scale_w, (K, D * KERNEL)).astype(np.float32)
    b = np.zeros(K, np.float32)

    # Output layer: (K, C)
    scale_out = math.sqrt(6.0 / (K + C))
    W_out = rng.uniform(-scale_out, scale_out, (K, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W, b, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, 64)
            yb = y[idx]                # (B,)
            B = xb.shape[0]

            # Forward
            x_emb = emb[xb]            # (B, 64, D)
            col = im2col(x_emb, KERNEL)  # (B, 62, D*KERNEL)
            conv = col @ W.T + b       # (B, 62, K)
            relu = np.maximum(conv, 0)
            pool, argmax = np.max(relu, axis=1), np.argmax(relu, axis=1)  # (B, K), (B, K)
            scores = pool @ W_out + b_out  # (B, C)

            # Softmax cross-entropy
            log_sum_exp = np.log(np.sum(np.exp(scores - scores.max(axis=1, keepdims=True)), axis=1, keepdims=True))
            log_probs = scores - scores.max(axis=1, keepdims=True) - log_sum_exp
            loss = -log_probs[np.arange(B), yb].mean()

            # Backward
            d_scores = np.exp(log_probs)
            d_scores[np.arange(B), yb] -= 1
            d_scores /= B

            d_W_out = pool.T @ d_scores
            d_b_out = d_scores.sum(axis=0)
            d_pool = d_scores @ W_out.T

            d_relu = np.zeros_like(relu)
            for k in range(K):
                d_relu[np.arange(B), argmax[:, k], k] = d_pool[:, k]
            d_conv = d_relu * (conv > 0)

            d_W = np.einsum('bik,bij->kj', d_conv, col)
            d_b = d_conv.sum(axis=(0, 1))
            d_col = d_conv @ W

            # Fold d_col back to d_x_emb
            d_x_emb = np.zeros_like(x_emb)
            for offset in range(KERNEL):
                d_x_emb[:, offset:offset+62, :] += d_col[:, :, offset*D:(offset+1)*D]

            d_emb = np.zeros_like(emb)
            np.add.at(d_emb, xb, d_x_emb)

            grads = [d_emb, d_W, d_b, d_W_out, d_b_out]

            # L2 regularization
            for i, p in enumerate(params):
                if p.ndim > 1:  # don't regularize biases
                    grads[i] += L2 * p

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    header = struct.pack("<6i", MAGIC, d, D, K, C, KERNEL)
    body = (
        emb.astype("<f4").tobytes() +
        W.astype("<f4").tobytes() +
        b.astype("<f4").tobytes() +
        W_out.astype("<f4").tobytes() +
        b_out.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0/1). */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], K = hd[3], C = hd[4], KERNEL = hd[5];
    if (d != 64 || C != 2 || KERNEL != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24 + 4L * (256L * D + (long)K * D * KERNEL + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W = emb + 256L * D;
    const float *b = W + (long)K * D * KERNEL;
    const float *W_out = b + K;
    const float *b_out = W_out + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float embedded[64][8];   // D=8 max, but we use D from header
    float max_vals[16];      // K=16 max
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            int idx = xi[t];
            for (int j = 0; j < D; j++) embedded[t][j] = emb[idx * D + j];
        }

        // Conv1D + ReLU + GlobalMaxPool
        for (int f = 0; f < K; f++) {
            float maxv = -INFINITY;
            for (int t = 0; t <= d - KERNEL; t++) {
                float sum = b[f];
                for (int o = 0; o < KERNEL; o++) {
                    for (int j = 0; j < D; j++) {
                        sum += embedded[t + o][j] * W[f * D * KERNEL + o * D + j];
                    }
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > maxv) maxv = relu;
            }
            max_vals[f] = maxv;
        }

        // Linear classifier
        scores[0] = b_out[0];
        scores[1] = b_out[1];
        for (int f = 0; f < K; f++) {
            scores[0] += max_vals[f] * W_out[f * C + 0];
            scores[1] += max_vals[f] * W_out[f * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```