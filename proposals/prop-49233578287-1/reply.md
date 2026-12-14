```hypothesis
We propose label-char-cnn: a character-level CNN with shared embeddings and a single convolutional layer followed by max-over-time pooling. Weight sharing across the 16-byte context captures local n-gram features more efficiently than fixed n-gram tables, while the convolutional structure generalizes better than a fully connected net on one-hot positions. The model is tiny (≈12k parameters) and inference is a few hundred FLOPs/item. If dev accuracy does not exceed label-kn's 0.5157, the hypothesis fails.
```

```python
"""label-char-cnn: character-level CNN with shared embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: embedding (65 classes) -> conv1d (kernel=3, H filters, ReLU) -> max-over-time pooling -> linear -> 65 classes.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights file: magic 0x434E4E45, d,D,H,C,K; mapping[256]; E[C,D]; W_conv[H,K*D]; b_conv[H]; W_lin[H,C]; b_lin[C] (all float32)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
D = 32          # embedding dimension
H = 64          # number of conv filters
K = 3           # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x434E4E45  # "CNN\0" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    class_chars = card["class_chars"]   # list of 65 single-char strings

    # Build mapping from byte value (0-255) to class index (0-64)
    mapping = np.zeros(256, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        mapping[ord(ch)] = idx

    # Load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n = X_bytes.shape[0]

    # Convert to class indices
    X = mapping[X_bytes]                # (n, d) int
    y = mapping[y_bytes]                # (n,) int

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: (C, D)
    E = (rng.standard_normal((C, D)) * math.sqrt(1.0 / D)).astype(np.float32)
    # Conv weights: (H, K*D)
    W_conv = (rng.standard_normal((H, K * D)) * math.sqrt(2.0 / (K * D))).astype(np.float32)
    b_conv = np.zeros(H, dtype=np.float32)
    # Linear: (H, C)
    W_lin = (rng.standard_normal((H, C)) * math.sqrt(2.0 / H)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [E, W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_idx = X[idx]          # (B, d)
            yy = y[idx]             # (B,)
            B = x_idx.shape[0]

            # Forward
            emb = E[x_idx]                          # (B, d, D)
            # Extract patches for valid convolution: (B, d-K+1, K, D) -> (B, L, K*D) where L = d-K+1
            L = d - K + 1
            patches = np.lib.stride_tricks.sliding_window_view(emb, (K, D), axis=(1, 2))  # (B, L, 1, K, D)
            patches = patches.reshape(B, L, K * D)                                     # (B, L, K*D)
            conv_out = patches @ W_conv.T + b_conv       # (B, L, H)
            relu_out = np.maximum(conv_out, 0)           # (B, L, H)
            # Max over time
            pool_out = np.max(relu_out, axis=1)          # (B, H)
            argmax_pos = np.argmax(relu_out, axis=1)     # (B, H)
            logits = pool_out @ W_lin.T + b_lin          # (B, C)

            # Softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B                          # (B, C)

            # Backward
            # Linear
            dW_lin = dlogits.T @ pool_out + L2 * W_lin   # (C, H) -> transpose later
            db_lin = dlogits.sum(axis=0)
            dpool = dlogits @ W_lin                      # (B, H)

            # Max pooling backward
            drelu = np.zeros_like(relu_out)              # (B, L, H)
            drelu[np.arange(B)[:, None], argmax_pos, np.arange(H)] = dpool

            # ReLU backward
            dconv = drelu * (conv_out > 0)               # (B, L, H)

            # Conv backward
            db_conv = dconv.sum(axis=(0, 1))
            dW_conv = dconv.transpose(2, 0, 1).reshape(H, -1) @ patches.reshape(-1, K * D)
            dW_conv = dW_conv / B + L2 * W_conv
            dpatches = dconv @ W_conv                    # (B, L, K*D)

            # Embedding backward
            dpatches = dpatches.reshape(B, L, K, D)
            demb = np.zeros_like(emb)                    # (B, d, D)
            for i in range(K):
                demb[:, i:i+L, :] += dpatches[:, :, i, :]
            dE = np.zeros_like(E)
            np.add.at(dE, x_idx.ravel(), demb.ravel().reshape(-1, D))
            dE = dE / B + L2 * E

            grads = [dE, dW_conv, db_conv, dW_lin.T, db_lin]  # match param order

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights file
    # Header: magic, d, D, H, C, K (5 int32)
    header = struct.pack("<6i", MAGIC, d, D, H, C, K)
    # Mapping: 256 uint8
    map_bytes = mapping.tobytes()
    # Parameters in order: E, W_conv, b_conv, W_lin, b_lin
    param_bytes = (E.astype("<f4").tobytes() +
                   W_conv.astype("<f4").tobytes() +
                   b_conv.astype("<f4").tobytes() +
                   W_lin.astype("<f4").tobytes() +
                   b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + map_bytes + param_bytes)


if __name__ == "__main__":
    main()
```

```c
/* label-char-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index (0..64).
 * Weights format: magic 0x434E4E45, int32 d,D,H,C,K; uint8 map[256];
 * float32 E[C*D], W_conv[H*K*D], b_conv[H], W_lin[H*C], b_lin[C]. */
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
    int32_t *hdr = (int32_t *)wb;
    if (nw < 24 || hdr[0] != 0x434E4E45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], D = hdr[2], H = hdr[3], C = hdr[4], K = hdr[5];
    if (d != 16 || K != 3 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 24 + 256 + (long)C * D + (long)H * K * D + H + (long)H * C + C;
    expected *= 4; /* all float32 except mapping */
    expected += 24 + 256; /* header + mapping */
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *map = wb + 24;
    float *ptr = (float *)(wb + 24 + 256);
    float *E = ptr; ptr += C * D;
    float *W_conv = ptr; ptr += H * K * D;
    float *b_conv = ptr; ptr += H;
    float *W_lin = ptr; ptr += H * C;
    float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc((size_t)d * D * sizeof(float));
    float *conv_out = malloc((size_t)(d - K + 1) * H * sizeof(float));
    float *pool_out = malloc((size_t)H * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Embedding lookup */
        for (int t = 0; t < d; t++) {
            int idx = map[xi[t]];
            const float *e = E + (size_t)idx * D;
            memcpy(emb + t * D, e, D * sizeof(float));
        }

        /* Conv1D valid, kernel=3 */
        int L = d - K + 1; /* 14 */
        for (int p = 0; p < L; p++) {
            for (int h = 0; h < H; h++) {
                float sum = b_conv[h];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = W_conv + (size_t)h * K * D + kk * D;
                    const float *e = emb + (p + kk) * D;
                    for (int dd = 0; dd < D; dd++) sum += e[dd] * w[dd];
                }
                conv_out[p * H + h] = sum > 0.0f ? sum : 0.0f; /* ReLU fused */
            }
        }

        /* Max-over-time pooling */
        for (int h = 0; h < H; h++) {
            float maxv = conv_out[h];
            for (int p = 1; p < L; p++) {
                float v = conv_out[p * H + h];
                if (v > maxv) maxv = v;
            }
            pool_out[h] = maxv;
        }

        /* Linear layer */
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int h = 0; h < H; h++) sum += pool_out[h] * W_lin[(size_t)h * C + c];
            logits[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```