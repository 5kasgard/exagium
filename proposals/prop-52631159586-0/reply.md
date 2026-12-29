```hypothesis
Family: cnn1d (two-layer 1D CNN with global max pooling).  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that convolutions capture better than per-byte linear models. Two conv layers with ReLU and pooling give translation invariance and hierarchical features while staying tiny (≈11 kB weights).  
Failure signal: If dev accuracy ≤ label-linear + 0.005, the extra complexity is not justified.
```

```python
"""cnn1d: two-layer 1D CNN for fixed-byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: embed(256→4) → conv1d(4→16, k=3, pad=1) → ReLU → maxpool(2)
              → conv1d(16→32, k=3, pad=1) → ReLU → maxpool(2)
              → global maxpool → dense(32→2).
Exported as float32 little-endian with magic 0x434E4E31 ('CNN1')."""
import json, math, struct, sys

import numpy as np

# Fixed architecture hyperparameters
E = 4          # embedding dim
C1 = 16        # conv1 out channels
C2 = 32        # conv2 out channels
K1 = K2 = 3    # kernel sizes
P1 = P2 = 2    # pool sizes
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

def im2col_1d(x, k, pad):
    """x: (B, L, Cin) -> (B, L, Cin*k) with padding."""
    B, L, Cin = x.shape
    if pad:
        x = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(x, (k, Cin), axis=(1,2))
    # cols shape: (B, L, 1, k, Cin) -> (B, L, k*Cin)
    return cols.reshape(B, L, k * Cin)

def maxpool_1d(x, pool):
    """x: (B, L, C) -> (B, L//pool, C) assuming L divisible by pool."""
    B, L, C = x.shape
    x = x.reshape(B, L // pool, pool, C)
    return x.max(axis=2)

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) int. Returns gradient wrt logits (B, C)."""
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: 256 x E
    emb = rng.normal(0, 0.1, (256, E)).astype(np.float32)
    # Conv1: C1 x (E*K1)
    w1 = rng.normal(0, math.sqrt(2.0 / (E * K1)), (C1, E * K1)).astype(np.float32)
    b1 = np.zeros(C1, np.float32)
    # Conv2: C2 x (C1*K2)
    w2 = rng.normal(0, math.sqrt(2.0 / (C1 * K2)), (C2, C1 * K2)).astype(np.float32)
    b2 = np.zeros(C2, np.float32)
    # Dense: C x C2
    w3 = rng.normal(0, math.sqrt(2.0 / C2), (C, C2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, w1, b1, w2, b2, w3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute embedding lookup for all 256 values? We'll just index.
    # Training loop
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, d)
            yb = y[idx]                # (B,)
            B = xb.shape[0]

            # Forward
            # Embed: (B, d, E)
            x_emb = emb[xb]            # (B, d, E)
            # Conv1: im2col -> (B, d, E*K1) @ w1.T + b1
            col1 = im2col_1d(x_emb, K1, 1)          # (B, d, E*K1)
            conv1 = col1 @ w1.T + b1                 # (B, d, C1)
            relu1 = np.maximum(conv1, 0)
            pool1 = maxpool_1d(relu1, P1)            # (B, d//P1, C1)
            # Conv2
            col2 = im2col_1d(pool1, K2, 1)           # (B, d//P1, C1*K2)
            conv2 = col2 @ w2.T + b2                 # (B, d//P1, C2)
            relu2 = np.maximum(conv2, 0)
            pool2 = maxpool_1d(relu2, P2)            # (B, d//(P1*P2), C2)
            # Global max pool over time
            gmp = pool2.max(axis=1)                  # (B, C2)
            # Dense
            logits = gmp @ w3.T + b3                 # (B, C)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, yb)   # (B, C)

            # Backward
            # Dense
            grad_w3 = grad_logits.T @ gmp + L2 * w3
            grad_b3 = grad_logits.sum(axis=0)
            grad_gmp = grad_logits @ w3                # (B, C2)

            # Global max pool: route gradient to max positions
            # pool2 shape (B, T, C2), T = d//(P1*P2)
            T = pool2.shape[1]
            grad_pool2 = np.zeros_like(pool2)
            # For each batch and channel, find max indices over time
            max_idx = pool2.argmax(axis=1)             # (B, C2)
            for b in range(B):
                for c in range(C2):
                    grad_pool2[b, max_idx[b, c], c] = grad_gmp[b, c]

            # Maxpool2 backward: gradient distributed to max in each window
            # pool2 came from maxpool_1d(relu2, P2)
            grad_relu2 = np.zeros_like(relu2)
            # relu2 shape (B, T*P2, C2) -> (B, T, P2, C2)
            relu2_reshaped = relu2.reshape(B, T, P2, C2)
            grad_pool2_reshaped = grad_pool2.reshape(B, T, 1, C2)
            # Max positions in each pool window
            max_idx2 = relu2_reshaped.argmax(axis=2)   # (B, T, C2)
            for b in range(B):
                for ti in range(T):
                    for c in range(C2):
                        grad_relu2[b, ti * P2 + max_idx2[b, ti, c], c] = grad_pool2_reshaped[b, ti, 0, c]

            # ReLU2 backward
            grad_conv2 = grad_relu2 * (conv2 > 0)

            # Conv2 backward: col2 @ w2.T + b2
            # grad_conv2: (B, T, C2)
            # w2: (C2, C1*K2)
            grad_w2 = grad_conv2.reshape(-1, C2).T @ col2.reshape(-1, C1 * K2) + L2 * w2
            grad_b2 = grad_conv2.sum(axis=(0,1))
            grad_col2 = grad_conv2 @ w2                # (B, T, C1*K2)

            # col2 came from im2col_1d(pool1, K2, 1)
            # pool1 shape (B, T*P2, C1) -> (B, T, P2, C1)
            # We need to compute gradient wrt pool1 via col2 gradient.
            # col2 is (B, T, C1*K2) where each row is concatenation of K2 consecutive C1-channels.
            # We can use a simple loop or transpose convolution. Since sizes are small, loop.
            grad_pool1 = np.zeros_like(pool1)
            # pool1 length = T * P2
            L1 = pool1.shape[1]
            for b in range(B):
                for ti in range(T):
                    for ki in range(K2):
                        pos = ti + ki
                        if pos < L1:
                            grad_pool1[b, pos] += grad_col2[b, ti, ki * C1:(ki + 1) * C1]

            # Maxpool1 backward: similar to pool2
            # pool1 came from maxpool_1d(relu1, P1)
            T1 = pool1.shape[1]   # = d // P1
            grad_relu1 = np.zeros_like(relu1)
            relu1_reshaped = relu1.reshape(B, T1, P1, C1)
            grad_pool1_reshaped = grad_pool1.reshape(B, T1, 1, C1)
            max_idx1 = relu1_reshaped.argmax(axis=2)   # (B, T1, C1)
            for b in range(B):
                for ti in range(T1):
                    for c in range(C1):
                        grad_relu1[b, ti * P1 + max_idx1[b, ti, c], c] = grad_pool1_reshaped[b, ti, 0, c]

            # ReLU1 backward
            grad_conv1 = grad_relu1 * (conv1 > 0)

            # Conv1 backward
            # grad_conv1: (B, d, C1)
            # col1: (B, d, E*K1)
            grad_w1 = grad_conv1.reshape(-1, C1).T @ col1.reshape(-1, E * K1) + L2 * w1
            grad_b1 = grad_conv1.sum(axis=(0,1))
            grad_col1 = grad_conv1 @ w1                # (B, d, E*K1)

            # Embedding backward: grad_col1 comes from im2col_1d(x_emb, K1, 1)
            # x_emb: (B, d, E)
            grad_x_emb = np.zeros_like(x_emb)
            L_emb = d
            for b in range(B):
                for ti in range(L_emb):
                    for ki in range(K1):
                        pos = ti + ki - 1  # because pad=1
                        if 0 <= pos < L_emb:
                            grad_x_emb[b, pos] += grad_col1[b, ti, ki * E:(ki + 1) * E]

            # Embedding gradient: accumulate over batch and positions
            grad_emb = np.zeros_like(emb)
            for b in range(B):
                for pos in range(L_emb):
                    idx_val = xb[b, pos]
                    grad_emb[idx_val] += grad_x_emb[b, pos]

            # Adam update
            grads = [grad_emb, grad_w1, grad_b1, grad_w2, grad_b2, grad_w3, grad_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training, write weights.bin
    # Header: magic, d, E, C1, C2, K1, K2, P1, P2, C
    header = struct.pack("<10i", 0x434E4E31, d, E, C1, C2, K1, K2, P1, P2, C)
    # Data: emb (256,E), w1 (C1, E*K1), b1 (C1), w2 (C2, C1*K2), b2 (C2), w3 (C, C2), b3 (C)
    data = (emb.astype("<f4").tobytes() +
            w1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
            w2.astype("<f4").tobytes() + b2.astype("<f4").tobytes() +
            w3.astype("<f4").tobytes() + b3.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + data)

if __name__ == "__main__":
    main()
```

```c
/* cnn1d inference: ./infer weights.bin in.rec N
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

#define MAX(a,b) ((a) > (b) ? (a) : (b))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 40 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C1 = hd[3], C2 = hd[4];
    int K1 = hd[5], K2 = hd[6], P1 = hd[7], P2 = hd[8], C = hd[9];
    if (d != 64 || E != 4 || C1 != 16 || C2 != 32 || K1 != 3 || K2 != 3 || P1 != 2 || P2 != 2 || C != 2) {
        fprintf(stderr, "unexpected architecture constants\n"); return 3;
    }
    long expected = 40 + 4L * (256L * E + C1 * E * K1 + C1 + C2 * C1 * K2 + C2 + C * C2 + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 10);
    const float *w1 = emb + 256 * E;
    const float *b1 = w1 + C1 * E * K1;
    const float *w2 = b1 + C1;
    const float *b2 = w2 + C2 * C1 * K2;
    const float *w3 = b2 + C2;
    const float *b3 = w3 + C * C2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Allocate intermediate buffers (max sizes)
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv1 = malloc(d * C1 * sizeof(float));
    float *pool1 = malloc((d / P1) * C1 * sizeof(float));
    float *conv2 = malloc((d / P1) * C2 * sizeof(float));
    float *pool2 = malloc((d / (P1 * P2)) * C2 * sizeof(float));
    float *gmp = malloc(C2 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            for (int c = 0; c < E; c++) x_emb[t * E + c] = e[c];
        }

        // Conv1: kernel 3, pad 1, stride 1
        for (int t = 0; t < d; t++) {
            for (int oc = 0; oc < C1; oc++) {
                float sum = b1[oc];
                for (int ki = 0; ki < K1; ki++) {
                    int ti = t + ki - 1; // pad=1
                    if (ti >= 0 && ti < d) {
                        const float *w = w1 + oc * E * K1 + ki * E;
                        const float *in = x_emb + ti * E;
                        for (int ic = 0; ic < E; ic++) sum += in[ic] * w[ic];
                    }
                }
                conv1[t * C1 + oc] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // MaxPool1: kernel 2, stride 2
        int L1 = d / P1;
        for (int t = 0; t < L1; t++) {
            for (int c = 0; c < C1; c++) {
                float m = conv1[(t * 2) * C1 + c];
                float v2 = conv1[(t * 2 + 1) * C1 + c];
                if (v2 > m) m = v2;
                pool1[t * C1 + c] = m;
            }
        }

        // Conv2: kernel 3, pad 1, stride 1
        for (int t = 0; t < L1; t++) {
            for (int oc = 0; oc < C2; oc++) {
                float sum = b2[oc];
                for (int ki = 0; ki < K2; ki++) {
                    int ti = t + ki - 1;
                    if (ti >= 0 && ti < L1) {
                        const float *w = w2 + oc * C1 * K2 + ki * C1;
                        const float *in = pool1 + ti * C1;
                        for (int ic = 0; ic < C1; ic++) sum += in[ic] * w[ic];
                    }
                }
                conv2[t * C2 + oc] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // MaxPool2: kernel 2, stride 2
        int L2 = L1 / P2;
        for (int t = 0; t < L2; t++) {
            for (int c = 0; c < C2; c++) {
                float m = conv2[(t * 2) * C2 + c];
                float v2 = conv2[(t * 2 + 1) * C2 + c];
                if (v2 > m) m = v2;
                pool2[t * C2 + c] = m;
            }
        }

        // Global max pool over time
        for (int c = 0; c < C2; c++) {
            float m = pool2[c];
            for (int t = 1; t < L2; t++) {
                float v = pool2[t * C2 + c];
                if (v > m) m = v;
            }
            gmp[c] = m;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int ic = 0; ic < C2; ic++) sum += gmp[ic] * w3[c * C2 + ic];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv1); free(pool1); free(conv2); free(pool2); free(gmp); free(logits);
    if (x) free(x);
    return 0;
}
```