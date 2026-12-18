```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D convolution can detect better than per-byte linear weights. The model has ~130 parameters (16 filters of size 5) so inference is a few hundred FLOPs/item, far cheaper than an MLP.  
Falsification: If dev accuracy does not beat label-linear by ≥0.5% (absolute) the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D convolution (K filters, length L), ReLU, global max pooling, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic(0x434E4E31), d, K, L, C; then float32 conv_w[K][L], conv_b[K], lin_w[K][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

# Architecture hyperparameters
K = 16          # number of filters
L = 5           # kernel length
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x434E4E31  # 'CNN1' in little-endian bytes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize_bytes(X_bytes):
    """Convert uint8 bytes (0..255) to float32 in [-4, 4] as per card description."""
    return (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize once
    X = normalize_bytes(X_bytes)   # (n, d)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # He init for conv (ReLU)
    conv_w = (rng.normal(0, math.sqrt(2.0 / L), size=(K, L))).astype(np.float32)
    conv_b = np.zeros(K, dtype=np.float32)
    # Xavier init for linear
    lin_w = (rng.normal(0, math.sqrt(2.0 / (K + C)), size=(K, C))).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute output length of convolution
    conv_out_len = d - L + 1  # 60

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]          # (B, d)
            y_batch = y[idx]          # (B,)
            B = x_batch.shape[0]

            # Forward: convolution
            # We'll compute conv_out for each filter and position
            conv_out = np.zeros((B, K, conv_out_len), dtype=np.float32)
            for k in range(K):
                w = conv_w[k]         # (L,)
                b = conv_b[k]
                # vectorized over batch and positions
                for p in range(conv_out_len):
                    conv_out[:, k, p] = np.dot(x_batch[:, p:p+L], w) + b

            # ReLU
            relu_out = np.maximum(conv_out, 0)

            # Global max pooling per filter
            pool_out = np.max(relu_out, axis=2)          # (B, K)
            pool_argmax = np.argmax(relu_out, axis=2)    # (B, K)

            # Linear
            scores = pool_out @ lin_w + lin_b            # (B, C)

            # Softmax + cross-entropy gradient
            max_scores = np.max(scores, axis=1, keepdims=True)
            exp_scores = np.exp(scores - max_scores)
            probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            d_scores = probs / B                         # (B, C)

            # Backward linear
            d_lin_w = pool_out.T @ d_scores + L2 * lin_w
            d_lin_b = np.sum(d_scores, axis=0)
            d_pool = d_scores @ lin_w.T                  # (B, K)

            # Backward max pooling
            d_relu = np.zeros_like(relu_out)
            for k in range(K):
                d_relu[np.arange(B), k, pool_argmax[:, k]] = d_pool[:, k]

            # Backward ReLU
            d_conv = d_relu * (conv_out > 0)

            # Backward convolution
            d_conv_w = np.zeros_like(conv_w)
            d_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                d_conv_b[k] = np.sum(d_conv[:, k, :])
                for p in range(conv_out_len):
                    # gradient wrt weights: sum over batch of d_conv * input patch
                    patch = x_batch[:, p:p+L]            # (B, L)
                    d_conv_w[k] += np.sum(d_conv[:, k, p:p+1] * patch, axis=0)

            # Adam updates
            grads = [d_conv_w, d_conv_b, d_lin_w, d_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    header = struct.pack("<5i", MAGIC, d, K, L, C)
    body = (
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: one byte class (0 or 1).
 * Weights format: int32 magic(0x434E4E31), d, K, L, C; float32 conv_w[K][L], conv_b[K], lin_w[K][C], lin_b[C]. */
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
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || K <= 0 || L <= 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int conv_out_len = d - L + 1;
    size_t expected = 20 + 4L * ((size_t)K * L + K + (size_t)K * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + (size_t)K * L;
    const float *lin_w = conv_b + K;
    const float *lin_b = lin_w + (size_t)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *conv_out = (float *)malloc(K * conv_out_len * sizeof(float));
    float *pool_out = (float *)malloc(K * sizeof(float));
    float *scores = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-4,4]
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // Convolution + ReLU
        for (int f = 0; f < K; f++) {
            const float *w = conv_w + f * L;
            float b = conv_b[f];
            float max_val = -1e30f;
            for (int p = 0; p < conv_out_len; p++) {
                float sum = b;
                for (int l = 0; l < L; l++) sum += xf[p + l] * w[l];
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > max_val) max_val = relu;
            }
            pool_out[f] = max_val;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < K; f++) sum += pool_out[f] * lin_w[f * C + c];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pool_out); free(scores);
    return 0;
}
```