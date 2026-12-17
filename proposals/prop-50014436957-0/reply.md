```hypothesis
Family: label-conv1d – a tiny 1D CNN with shared filters, global max-pooling, and a linear head.
Why: The input is a 64‑step quantized sinusoid; anomalies (spikes, level/frequency shifts) are local or global temporal patterns. A convolutional layer with a few filters can detect these motifs with translation invariance, while the linear head classifies. It adds only ~1 k multiply‑adds per sample vs. label‑linear’s full dense layer, so it should be faster and more accurate.
Failure signal: If dev accuracy does not exceed label‑linear by ≥0.5 pp or if inference cost (instructions/item) is higher, the family does not meet its goal.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-scoring -> conv1d (F filters, kernel K, valid) -> ReLU -> global max pool -> linear -> 2-class softmax.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic (seed=1)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
K = 3          # kernel size
F = 8          # number of filters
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

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization (float64 for stability)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)   # (n, d)

    # Initialize parameters
    # conv weights: (F, K)
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # linear weights: (F, C)
    W_lin = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bs = len(yy)

            # Forward
            # conv: (bs, d-K+1, F)
            conv_out = np.zeros((bs, d - K + 1, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += z[:, k:k + d - K + 1] * W_conv[f, k]
                conv_out[:, :, f] += b_conv[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0.0)
            # global max pool over time -> (bs, F)
            pooled = relu_out.max(axis=1)
            # linear
            logits = pooled @ W_lin + b_lin   # (bs, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yy] -= 1.0
            grad_logits = (probs / bs).astype(np.float32)   # (bs, C)

            # Backprop linear
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin.T   # (bs, F)

            # Backprop max pool: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            max_pos = relu_out.argmax(axis=1)   # (bs, F)
            for f in range(F):
                grad_relu[np.arange(bs), max_pos[:, f], f] = grad_pooled[:, f]

            # Backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                for k in range(K):
                    grad_W_conv[f, k] = np.sum(z[:, k:k + d - K + 1] * grad_conv[:, :, f]) + L2 * W_conv[f, k]
                grad_b_conv[f] = np.sum(grad_conv[:, :, f])

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Header: magic, d, K, F, C (all int32)
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, K, F, C)
    # Data: mean[d], std[d], W_conv[F*K], b_conv[F], W_lin[F*C], b_lin[C] (all float32 little-endian)
    data = (mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + data)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte (class 0 or 1). */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected size: 5*4 + (d+d+F*K+F+F*C+C)*4
    long expected = 20L + (long)(d + d + F*K + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 20);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *W_conv = ptr; ptr += F * K;
    float *b_conv = ptr; ptr += F;
    float *W_lin = ptr; ptr += F * C;
    float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm_in[64];
    float conv_out[8][62]; // F x (d-K+1)
    float pooled[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) norm_in[j] = (xi[j] - mean[j]) / std[j];

        // Convolution + bias
        for (int f = 0; f < F; f++) {
            for (int p = 0; p <= d - K; p++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) sum += norm_in[p + kk] * W_conv[f * K + kk];
                conv_out[f][p] = sum;
            }
        }

        // ReLU + global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p <= d - K; p++) {
                float v = conv_out[f][p];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv > 0.0f ? maxv : 0.0f;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[f * C + c];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```