```hypothesis
Family: label-conv1d (1D convolutional net with per-position byte embeddings, kernel=3, global max-pool, tiny dense head).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change). Convolutions capture local structure better than per-byte linear models; global max-pool gives shift invariance for spikes/shifts. Embedding dimension 4, 8 filters keeps params ~1.1k → fast inference.
Failure signal: Dev accuracy does not exceed label-linear by ≥0.5% absolute, or inference cost per item more than doubles.
```

```python
"""label-conv1d: 1D conv net for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: per-position byte embeddings (64×256×D) → conv1d (K filters, width 3, pad 1) → ReLU → global max-pool → dense (2).
Exported weights: magic 0x434F4E56, d, D, K, C; then float32 arrays in order:
  emb[d][256][D], W_conv[K][D][3], b_conv[K], W_dense[K][C], b_dense[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
D = 4          # embedding dimension per position
K = 8          # number of conv filters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x434F4E56  # "CONV"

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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)      # (64, 256, D)
    W_conv = (rng.normal(0, math.sqrt(2.0 / (D * 3)), (K, D, 3))).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_dense = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_dense, b_dense]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute one-hot targets for speed
    y_onehot = np.eye(C, dtype=np.float32)[y]

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, 64) uint8
            yb = y_onehot[idx]          # (B, 2)
            B = xb.shape[0]

            # ----- Forward -----
            # Embedding lookup: (B, 64, D)
            e = emb[np.arange(d)[None, :], xb]   # fancy indexing: (B, 64, D)

            # Conv1d with padding 1
            # Pad time dimension: (B, 66, D)
            ep = np.pad(e, ((0,0), (1,1), (0,0)), mode='constant')
            # im2col: (B, 64, D*3)
            col = np.lib.stride_tricks.sliding_window_view(ep, (3, D), axis=(1,2))[:, :, 0, :]  # (B, 64, 3, D) -> (B, 64, 3*D)
            col = col.reshape(B, 64, D*3)
            # (B, 64, D*3) @ (D*3, K) -> (B, 64, K)
            conv_out = col @ W_conv.reshape(D*3, K).T + b_conv   # (B, 64, K)
            h = np.maximum(conv_out, 0)                          # ReLU

            # Global max pooling over time
            pool_max = h.max(axis=1)                             # (B, K)
            argmax_t = h.argmax(axis=1)                          # (B, K) for backward

            # Dense
            logits = pool_max @ W_dense + b_dense                # (B, 2)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.sum(yb * np.log(probs + 1e-12)) / B
            # L2 regularization
            l2_loss = 0.5 * L2 * sum(np.sum(p*p) for p in params)
            loss += l2_loss

            # ----- Backward -----
            d_logits = (probs - yb) / B                          # (B, 2)

            # Dense
            d_W_dense = pool_max.T @ d_logits + L2 * W_dense
            d_b_dense = d_logits.sum(axis=0)
            d_pool = d_logits @ W_dense.T                        # (B, K)

            # Global max pooling backward
            d_h = np.zeros_like(h)
            # Scatter gradients to argmax positions
            for k in range(K):
                d_h[np.arange(B), argmax_t[:, k], k] = d_pool[:, k]

            # ReLU
            d_conv = d_h * (conv_out > 0)

            # Conv backward
            # d_conv: (B, 64, K)
            # col: (B, 64, D*3)
            d_W_conv = (col.reshape(-1, D*3).T @ d_conv.reshape(-1, K)).T.reshape(K, D, 3) + L2 * W_conv
            d_b_conv = d_conv.sum(axis=(0,1))
            d_col = d_conv @ W_conv.reshape(D*3, K)              # (B, 64, D*3)
            d_col = d_col.reshape(B, 64, 3, D)

            # Backprop through im2col to padded embeddings
            d_ep = np.zeros_like(ep)
            # d_col indices: (b, t, offset, c) -> d_ep[b, t+offset, c]
            for offset in range(3):
                d_ep[:, offset:offset+64, :] += d_col[:, :, offset, :]

            # Remove padding
            d_e = d_ep[:, 1:65, :]                               # (B, 64, D)

            # Embedding backward: accumulate gradients per (position, byte)
            d_emb = np.zeros_like(emb)
            # xb: (B, 64) uint8, d_e: (B, 64, D)
            # We can use np.add.at for each position
            for j in range(d):
                np.add.at(d_emb[j], xb[:, j], d_e[:, j, :])

            grads = [d_emb, d_W_conv, d_b_conv, d_W_dense, d_b_dense]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ----- Export weights -----
    # Flatten in agreed order
    out = struct.pack("<5i", MAGIC, d, D, K, C)
    out += emb.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434F4E56, int32 d, D, K, C; then float32 arrays:
 *   emb[d][256][D], W_conv[K][D][3], b_conv[K], W_dense[K][C], b_dense[C] */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || D <= 0 || K <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected weight size
    long expected = 20
        + 4L * d * 256 * D
        + 4L * K * D * 3
        + 4L * K
        + 4L * K * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += d * 256 * D;
    const float *W_conv = p; p += K * D * 3;
    const float *b_conv = p; p += K;
    const float *W_dense = p; p += K * C;
    const float *b_dense = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *e = malloc(sizeof(float) * d * D);        // (64, D)
    float *ep = malloc(sizeof(float) * (d+2) * D);   // (66, D) padded
    float *conv_out = malloc(sizeof(float) * d * K); // (64, K)
    float *pool_max = malloc(sizeof(float) * K);
    int *argmax_t = malloc(sizeof(int) * K);
    float *logits = malloc(sizeof(float) * C);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((j * 256 + xi[j]) * D);
            float *dst = e + j * D;
            memcpy(dst, src, D * sizeof(float));
        }

        // Pad with zeros (ep[0] and ep[d+1] are zero)
        memset(ep, 0, (d+2) * D * sizeof(float));
        memcpy(ep + D, e, d * D * sizeof(float)); // copy to positions 1..d

        // Conv1d: for each position t=0..63, each filter f
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < K; f++) {
                float sum = b_conv[f];
                for (int c = 0; c < D; c++) {
                    for (int o = 0; o < 3; o++) {
                        float w = W_conv[(f * D + c) * 3 + o];
                        float val = ep[((t + o) * D) + c];
                        sum += w * val;
                    }
                }
                conv_out[t * K + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global max pooling
        for (int f = 0; f < K; f++) {
            float maxv = -1e30f;
            int maxpos = 0;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * K + f];
                if (v > maxv) { maxv = v; maxpos = t; }
            }
            pool_max[f] = maxv;
            argmax_t[f] = maxpos;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < K; f++) {
                sum += pool_max[f] * W_dense[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        out_byte = best;
        put_rec(stdout, &out_byte, 1);
    }

    free(e); free(ep); free(conv_out); free(pool_max); free(argmax_t); free(logits);
    if (x) free(x);
    return 0;
}
```