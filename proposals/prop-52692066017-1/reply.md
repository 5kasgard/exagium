```hypothesis
Family: label-cnn1d. A tiny 1D CNN with byte embeddings, width-3 convolutions, global max-pooling, and a linear head.
Why it should win: The anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear model on per-byte z-scores cannot capture jointly. A 1D CNN with a small receptive field can detect these patterns translation-invariantly, while the embedding layer learns a distributed representation of the quantized amplitudes. The model has ~2.5k parameters, trains in seconds, and runs in a few microseconds per item.
Failure signal: If dev accuracy is not >0.98 (linear baseline ~0.95), the architecture is too weak or the quantization loses too much information.
```

```python
"""label-cnn1d: 1D CNN with byte embeddings for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: Embedding(256, E=8) -> Conv1d(K=16, kernel=3, pad=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E4E31, d, E, K, C; then float32 arrays in order:
embedding[256*E], conv_weight[K*3*E], conv_bias[K], linear_weight[C*K], linear_bias[C]."""
import json, math, struct, sys

import numpy as np

E = 8          # embedding dimension
K = 16         # number of conv filters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) int. Returns dL/dlogits (B, C)."""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: (256, E)
    emb = (rng.normal(0, 1, (256, E)) * math.sqrt(1.0 / E)).astype(np.float32)
    # Conv: weight (K, 3*E), bias (K,)
    fan_in = 3 * E
    conv_w = (rng.normal(0, 1, (K, fan_in)) * math.sqrt(2.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    # Linear: weight (C, K), bias (C,)
    lin_w = (rng.normal(0, 1, (C, K)) * math.sqrt(2.0 / K)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 64) uint8
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # ----- Forward -----
            # Embedding lookup: (B, 64, E)
            x_emb = emb[xb]      # fancy indexing works

            # Pad time dimension: (B, 66, E)
            x_pad = np.pad(x_emb, ((0,0),(1,1),(0,0)), mode='constant')

            # Im2col: (B, 64, 3*E)
            col = np.lib.stride_tricks.sliding_window_view(x_pad, (3, E), axis=(1,2)).squeeze(3)
            # col shape: (B, 64, 3, E) -> reshape to (B, 64, 3*E)
            col = col.reshape(B, 64, -1)

            # Conv: (B, 64, K)
            conv_out = col @ conv_w.T + conv_b   # (B, 64, K)

            # ReLU
            relu_out = np.maximum(conv_out, 0)

            # Global max pool over time: (B, K)
            pool_out = relu_out.max(axis=1)
            # Need argmax for backward
            pool_argmax = relu_out.argmax(axis=1)   # (B, K)

            # Linear: (B, C)
            logits = pool_out @ lin_w.T + lin_b

            # Loss gradient
            dlogits = softmax_cross_entropy_grad(logits, yb)   # (B, C)

            # ----- Backward -----
            # Linear
            dlin_w = dlogits.T @ pool_out + L2 * lin_w          # (C, K)
            dlin_b = dlogits.sum(axis=0)                        # (C,)
            dpool = dlogits @ lin_w                             # (B, K)

            # Max pool backward
            drelu = np.zeros_like(relu_out)                     # (B, 64, K)
            for b in range(B):
                for k in range(K):
                    drelu[b, pool_argmax[b, k], k] = dpool[b, k]

            # ReLU backward
            dconv = drelu * (conv_out > 0)                      # (B, 64, K)

            # Conv backward
            # dconv_w = sum_b sum_t dconv[b,t,:]^T @ col[b,t,:]
            dconv_w = np.zeros_like(conv_w)
            dconv_b = dconv.sum(axis=(0,1))                     # (K,)
            for b in range(B):
                # col[b]: (64, 3*E), dconv[b]: (64, K)
                dconv_w += dconv[b].T @ col[b]                  # (K, 3*E)
            dconv_w += L2 * conv_w

            # Gradient w.r.t col (for embedding backward)
            dcol = dconv @ conv_w                               # (B, 64, 3*E)
            # Reshape to (B, 64, 3, E)
            dcol = dcol.reshape(B, 64, 3, E)

            # Gradient w.r.t padded embeddings (B, 66, E)
            dpad = np.zeros((B, 66, E), dtype=np.float32)
            for t in range(64):
                dpad[:, t:t+3, :] += dcol[:, t, :, :]
            # Remove padding
            demb_pad = dpad[:, 1:65, :]                         # (B, 64, E)

            # Embedding backward: scatter-add
            demb = np.zeros_like(emb)
            np.add.at(demb, xb, demb_pad)

            grads = [demb, dconv_w, dconv_b, dlin_w, dlin_b]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ----- Save weights -----
    # Header: magic, d, E, K, C
    header = struct.pack("<5i", 0x434E4E31, d, E, K, C)
    # Flatten in order
    emb_f = emb.astype("<f4").tobytes()
    conv_w_f = conv_w.astype("<f4").tobytes()
    conv_b_f = conv_b.astype("<f4").tobytes()
    lin_w_f = lin_w.astype("<f4").tobytes()
    lin_b_f = lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + emb_f + conv_w_f + conv_b_f + lin_w_f + lin_b_f)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0 or 1).
 * Weights format: magic 0x434E4E31, d, E, K, C; then float32 arrays:
 *   embedding[256*E], conv_weight[K*3*E], conv_bias[K], linear_weight[C*K], linear_bias[C].
 * All little-endian. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || E <= 0 || K <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected_floats = 256L * E + 3L * E * K + K + C * K + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + 3 * E * K;
    const float *lin_w = conv_b + K;
    const float *lin_b = lin_w + C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers (max sizes: d=64, E=8, K=16)
    float x_emb[64 * 8];          // (64, E)
    float x_pad[66 * 8];          // (66, E)
    float conv_out[64 * 16];      // (64, K)
    float pool_out[16];           // (K)
    float logits[2];              // (C)

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            for (int j = 0; j < E; j++) x_emb[t * E + j] = e[j];
        }

        // Pad with zeros
        memset(x_pad, 0, E * sizeof(float));                 // t=0
        memcpy(x_pad + E, x_emb, d * E * sizeof(float));     // t=1..64
        memset(x_pad + (d + 1) * E, 0, E * sizeof(float));   // t=65

        // Conv1d: for each position t=0..63, each filter f=0..K-1
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                const float *w = conv_w + f * (3 * E);
                const float *window = x_pad + t * E;  // 3*E elements
                for (int jj = 0; jj < 3 * E; jj++) sum += window[jj] * w[jj];
                // ReLU
                conv_out[t * K + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool over time
        for (int f = 0; f < K; f++) {
            float mx = conv_out[f];  // t=0
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * K + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            const float *w = lin_w + c * K;
            for (int f = 0; f < K; f++) sum += pool_out[f] * w[f];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```