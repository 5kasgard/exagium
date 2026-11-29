```hypothesis
We propose label-cnn: a 1D convolutional network with global max pooling. The 16-byte context is treated as a sequence; a convolutional layer (64 filters, kernel 3) captures local n-gram patterns that a linear model misses, while max pooling gives position invariance. This should beat label-linear (0.3375) on dev accuracy. If it does not, it indicates that local interactions are insufficient or the model capacity is too low.
```
```python
"""label-cnn: 1D CNN with global max pooling for next-byte prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x434E4E31, int32 d, K, C, kernel; float32 conv_w[K][kernel][256], conv_b[K], lin_w[K][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 64               # number of filters
KERNEL = 3           # kernel size
PADDING = 1          # padding = (kernel-1)//2
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20
SAMPLES = 600000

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
    C = card["classes"]
    assert d == 16 and C == 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Hyperparameters chosen on tuning split (last 20% of train.in)
    rng = np.random.default_rng(SEED)

    # Initialize weights
    scale = math.sqrt(6.0 / (KERNEL * 256))
    conv_w = (rng.uniform(-1, 1, (K, KERNEL, 256)) * scale).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    scale2 = math.sqrt(6.0 / K)
    lin_w = (rng.uniform(-1, 1, (K, C)) * scale2).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Pre-pad indices for convolution (pad with 256, which is out of range)
    pad_val = 256
    # We'll handle padding by bounds checking in the loop for simplicity and memory efficiency.

    max_epochs = min(EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # conv_out[b, k, j] for j in 0..15
            conv_out = np.zeros((B, K, d), np.float32)
            for k in range(K):
                for o in range(KERNEL):
                    pos = np.arange(d) + o - PADDING
                    valid = (pos >= 0) & (pos < d)
                    # For valid positions, gather weights
                    # xb[:, pos[valid]] shape (B, V)
                    # We'll loop over valid positions to avoid large temporary arrays
                    for j in range(d):
                        p = j + o - PADDING
                        if 0 <= p < d:
                            bytes_at_p = xb[:, p]  # (B,)
                            conv_out[:, k, j] += conv_w[k, o, bytes_at_p]
                conv_out[:, k, :] += conv_b[k]

            relu_out = np.maximum(conv_out, 0)
            # Global max pooling
            pooled = np.max(relu_out, axis=2)  # (B, K)
            # Argmax for backward
            argmax = np.argmax(relu_out, axis=2)  # (B, K)

            scores = pooled @ lin_w + lin_b  # (B, C)
            # Softmax
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)

            # Loss gradient
            grad_scores = probs
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B

            # Backward linear
            grad_lin_w = pooled.T @ grad_scores
            grad_lin_b = grad_scores.sum(axis=0)
            grad_pooled = grad_scores @ lin_w.T  # (B, K)

            # Backward max pooling
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for k in range(K):
                    j_max = argmax[b, k]
                    grad_relu[b, k, j_max] = grad_pooled[b, k]

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward convolution
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                for o in range(KERNEL):
                    for j in range(d):
                        p = j + o - PADDING
                        if 0 <= p < d:
                            bytes_at_p = xb[:, p]
                            # Accumulate gradient for each byte value
                            # We can use np.add.at for vectorized accumulation
                            np.add.at(grad_conv_w[k, o], bytes_at_p, grad_conv[:, k, j])
                grad_conv_b[k] = grad_conv[:, k, :].sum()

            # Add L2 regularization
            grad_conv_w += L2 * conv_w
            grad_lin_w += L2 * lin_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, K, C, KERNEL)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: one byte class index. */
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
    int d = hd[1], K = hd[2], C = hd[3], kernel = hd[4];
    if (d != 16 || kernel != 3 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (K * kernel * 256 + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + K * kernel * 256;
    const float *lin_w = conv_b + K;
    const float *lin_b = lin_w + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(K * d * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convolution + ReLU
        for (int f = 0; f < K; f++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int o = 0; o < kernel; o++) {
                    int p = j + o - 1;  // padding = 1
                    if (p >= 0 && p < d) {
                        int byte = xi[p];
                        sum += conv_w[(f * kernel + o) * 256 + byte];
                    }
                }
                conv_out[f * d + j] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling
        for (int f = 0; f < K; f++) {
            float maxv = conv_out[f * d];
            for (int j = 1; j < d; j++) {
                float v = conv_out[f * d + j];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < K; f++) {
                sum += pooled[f] * lin_w[f * C + c];
            }
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```