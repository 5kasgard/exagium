```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 3, ReLU, global max pool, linear) on normalized byte sequences. It captures local temporal patterns (spikes, frequency shifts) and global level changes more efficiently than per-position linear models. Expected to exceed label-linear accuracy on dev with far fewer parameters (<<1k vs 32k) and lower inference cost. If dev accuracy does not improve, the hypothesis fails.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,) -> normalize -> Conv1D(8 filters, kernel=3, stride=1, valid) -> ReLU
-> GlobalMaxPool -> Linear(2) -> logits. Trained with Adam, L2, fixed seed."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
NUM_FILTERS = 8
KERNEL_SIZE = 3
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):  # x: uint8 array -> float32 [-1,1]
    return (x.astype(np.float32) - 127.5) / 127.5

def conv1d_valid(x, W, b):  # x: (B, L), W: (F, K), b: (F,) -> (B, L-K+1, F)
    B, L = x.shape
    F, K = W.shape
    out_len = L - K + 1
    out = np.zeros((B, out_len, F), dtype=np.float32)
    for f in range(F):
        for i in range(out_len):
            out[:, i, f] = np.dot(x[:, i:i+K], W[f]) + b[f]
    return out

def global_max_pool(x):  # x: (B, T, F) -> (B, F)
    return np.max(x, axis=1)

def linear(x, W, b):  # x: (B, F), W: (F, C), b: (C,) -> (B, C)
    return x @ W + b

def softmax_cross_entropy_grad(logits, y):  # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # gradient w.r.t logits

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    X = normalize(X_bytes)  # (n, 64)

    rng = np.random.default_rng(SEED)
    # Initialize parameters
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    b_fc = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]

            # Forward
            conv_out = conv1d_valid(x_batch, W_conv, b_conv)          # (B, 62, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = global_max_pool(relu_out)                      # (B, F)
            logits = linear(pool_out, W_fc, b_fc)                     # (B, C)

            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, y_batch)    # (B, C)

            # Backprop linear
            g_W_fc = pool_out.T @ g_logits + L2 * W_fc
            g_b_fc = g_logits.sum(axis=0)
            g_pool = g_logits @ W_fc.T                                # (B, F)

            # Backprop global max pool: route gradient to max positions
            g_relu = np.zeros_like(relu_out)
            # For each batch and filter, find max index in time
            max_idx = np.argmax(relu_out, axis=1)  # (B, F)
            for b in range(len(idx)):
                for f in range(NUM_FILTERS):
                    g_relu[b, max_idx[b, f], f] = g_pool[b, f]

            # Backprop ReLU
            g_conv = g_relu * (conv_out > 0)

            # Backprop conv
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            B_size, out_len, F = g_conv.shape
            for f in range(F):
                for k in range(KERNEL_SIZE):
                    # g_W_conv[f, k] = sum_{b,i} g_conv[b, i, f] * x_batch[b, i+k]
                    g_W_conv[f, k] = np.sum(g_conv[:, :, f] * x_batch[:, k:k+out_len])
                g_W_conv[f] += L2 * W_conv[f]
                g_b_conv[f] = np.sum(g_conv[:, :, f])

            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic: 0x434E4E31 ('CNN1' in little-endian bytes: 0x31,0x4E,0x4E,0x43)
    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    # Order: W_conv (F*K), b_conv (F), W_fc (F*C), b_fc (C)
    body = (W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1,1]
        float in[64];
        for (int j = 0; j < d; j++) in[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1D valid
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < out_len; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += in[t + kk] * W_conv[f * K + kk];
                }
                conv_out[t * F + f] = sum;
            }
        }

        // ReLU + Global Max Pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv > 0 ? maxv : 0.0f;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * W_fc[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```