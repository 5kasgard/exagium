```hypothesis
Family: label-cnn1d (1D CNN with global max pooling).  
Why: The 64-sample quantized sinusoids have local anomalies (spikes, level shifts, frequency changes) that a small 1D convolution can detect efficiently. A single conv layer (16 filters, kernel 3) + ReLU + global max pooling + linear classifier captures these patterns with few parameters and very low inference cost (≈3k multiply-adds).  
Failure signal: If dev accuracy ≤ label-linear (≈0.94) or instructions/item exceed 10k, the architecture is too weak or too heavy.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Architecture: Conv1D(16 filters, kernel=3, valid) -> ReLU -> GlobalMaxPool -> Dense(2).
Deterministic, single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 16          # number of filters
K = 3           # kernel size
VALID_LEN = 64 - K + 1  # 62

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [0,1]
    X = X_bytes.astype(np.float32) / 255.0  # (n, 64)

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)  # He init for ReLU
    b_conv = np.zeros(F, dtype=np.float32)
    W_out = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute im2col indices for valid convolution
    # For each output position p (0..61), the input window is X[:, p:p+K]
    # We'll just use slicing in the loop for simplicity (n=4000, small)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]           # (B, 64)
            yy = y[idx]          # (B,)
            B = len(idx)

            # Forward conv: (B, VALID_LEN, F)
            conv = np.zeros((B, VALID_LEN, F), dtype=np.float32)
            for f in range(F):
                w = W_conv[f]    # (K,)
                for p in range(VALID_LEN):
                    conv[:, p, f] = np.dot(x[:, p:p+K], w) + b_conv[f]
            # ReLU
            h = np.maximum(conv, 0)
            # Global max pool over time -> (B, F)
            pool_max = h.max(axis=1)
            pool_argmax = h.argmax(axis=1)  # (B, F)

            # Dense logits
            logits = pool_max @ W_out + b_out  # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B  # (B, C)

            # Gradients for dense
            dW_out = pool_max.T @ dlogits + L2 * W_out
            db_out = dlogits.sum(axis=0)

            # Backprop through max pool
            dpool = dlogits @ W_out.T  # (B, F)
            # Only the max position gets gradient
            dconv = np.zeros_like(conv)
            for b in range(B):
                for f in range(F):
                    p = pool_argmax[b, f]
                    dconv[b, p, f] = dpool[b, f]

            # ReLU gradient
            dconv[conv <= 0] = 0

            # Conv gradients
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for f in range(F):
                for p in range(VALID_LEN):
                    grad = dconv[:, p, f]  # (B,)
                    db_conv[f] += grad.sum()
                    # x[:, p:p+K] is (B, K), grad is (B,) -> outer sum
                    dW_conv[f] += (grad[:, None] * x[:, p:p+K]).sum(axis=0)
            dW_conv += L2 * W_conv

            grads = [dW_conv, db_conv, dW_out, db_out]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, C, F, K, then float32 arrays in order
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, C, F, K)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer.c: ./infer weights.bin in.rec N
 * 1D CNN: Conv1D(16, kernel=3, valid) -> ReLU -> GlobalMaxPool -> Dense(2) -> argmax.
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 16 || K != 3) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    const int VALID_LEN = d - K + 1;  // 62
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W_conv = p; p += F * K;
    const float *b_conv = p; p += F;
    const float *W_out = p; p += F * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float input_f[64];
    float conv_out[16];          // max pooled values per filter
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize to [0,1]
        for (int j = 0; j < d; j++) input_f[j] = xi[j] / 255.0f;

        // Convolution + ReLU + Global Max Pool
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int p = 0; p < VALID_LEN; p++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += input_f[p + kk] * W_conv[f * K + kk];
                }
                if (sum > 0.0f && sum > max_val) max_val = sum;
            }
            // If all ReLU outputs are <=0, max_val stays -inf; but ReLU would output 0.
            // Since we only care about max after ReLU, if max_val < 0, the max after ReLU is 0.
            conv_out[f] = (max_val > 0.0f) ? max_val : 0.0f;
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int f = 0; f < F; f++) {
                sum += conv_out[f] * W_out[f * C + c];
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