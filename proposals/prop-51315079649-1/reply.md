```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear). 
Why: Anomalies (spikes, level shifts, frequency changes) create local patterns in the 64-step sinusoid that a small convolutional layer can detect better than per-position independent tables. A few filters (K=8, size=5) with ReLU and max-pooling capture these patterns with minimal parameters (~66). 
Failure: If dev accuracy does not exceed label-linear (which uses only per-position statistics) or if inference cost per item increases significantly.
```

```python
"""label-conv1d: 1D convolution (K filters, size F) + ReLU + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic, d, K, F, C; float32 conv_w[K][F], conv_b[K], lin_w[K][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen a priori, no tuning split used)
K = 8          # number of filters
F = 5          # filter size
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

def dequantize(bytes_arr):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) * (8.0 / 255.0) - 4.0)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    X = dequantize(X_bytes)  # (n, d)

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # He initialization for conv weights (fan_in = F)
    scale = math.sqrt(2.0 / F)
    conv_w = (rng.normal(0, scale, (K, F)).astype(np.float32))
    conv_b = np.zeros(K, np.float32)
    # Linear layer: fan_in = K
    scale2 = math.sqrt(2.0 / K)
    lin_w = (rng.normal(0, scale2, (K, C)).astype(np.float32))
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, d)
            yy = y[idx]         # (B,)

            # Forward: convolution (valid, no padding) -> (B, K, d-F+1)
            B = x.shape[0]
            conv_out = np.zeros((B, K, d - F + 1), np.float32)
            for k in range(K):
                for i in range(F):
                    conv_out[:, k, :] += x[:, i:i+d-F+1] * conv_w[k, i]
            conv_out += conv_b[None, :, None]
            h = np.maximum(conv_out, 0)  # ReLU

            # Global max pooling over time -> (B, K)
            pool = h.max(axis=2)

            # Linear layer
            logits = pool @ lin_w + lin_b  # (B, C)

            # Softmax cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # Backprop linear
            grad_lin_w = pool.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T  # (B, K)

            # Backprop through max pooling (argmax)
            grad_h = np.zeros_like(h)
            # For each sample and filter, find max position
            max_pos = h.argmax(axis=2)  # (B, K)
            for b in range(B):
                for k in range(K):
                    grad_h[b, k, max_pos[b, k]] = grad_pool[b, k]

            # Backprop ReLU
            grad_conv = grad_h * (conv_out > 0)

            # Backprop convolution
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0, 2)) + L2 * conv_b
            for k in range(K):
                for i in range(F):
                    grad_conv_w[k, i] = (x[:, i:i+d-F+1] * grad_conv[:, k, :]).sum() + L2 * conv_w[k, i]

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434F4E31  # "CON1"
    out = struct.pack("<5i", magic, d, K, F, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weight format: magic(0x434F4E31), d, K, F, C; float32 conv_w[K][F], conv_b[K], lin_w[K][C], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || C != 2 || K <= 0 || F <= 0 || F > d) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 20L + 4L * ((long)K * F + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + (long)K * F;
    const float *lin_w = conv_b + K;
    const float *lin_b = lin_w + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_f = malloc(d * sizeof(float));
    float *conv_out = malloc((d - F + 1) * K * sizeof(float));
    float *pool = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Dequantize: (byte/255)*8 - 4
        for (int j = 0; j < d; j++) {
            x_f[j] = xi[j] * (8.0f / 255.0f) - 4.0f;
        }

        // Convolution (valid) + ReLU
        int out_len = d - F + 1;
        for (int f = 0; f < K; f++) {
            const float *w = conv_w + (long)f * F;
            float b = conv_b[f];
            float max_val = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float sum = b;
                for (int u = 0; u < F; u++) {
                    sum += x_f[t + u] * w[u];
                }
                if (sum > 0) {
                    if (sum > max_val) max_val = sum;
                } else {
                    if (0 > max_val) max_val = 0; // ReLU
                }
            }
            pool[f] = max_val;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < K; f++) {
                sum += pool[f] * lin_w[(long)f * C + c];
            }
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```