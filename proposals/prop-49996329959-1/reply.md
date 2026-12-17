```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear). 
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) in 64-sample sinusoids. A small 1D convolution with ReLU can detect these motifs; global max pooling aggregates the strongest response per filter, providing translation invariance. This should capture features that per-byte linear models miss, boosting accuracy with minimal compute (≈ 2k FLOPs/item). 
Failure: If dev accuracy does not exceed label-linear by ≥0.5%, the added complexity is not justified.
```

```python
"""label-conv1d: 1D conv + global max pool + linear for fixed-size byte sequences.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x434F4E31), d, num_filters, kernel_size, C,
  mean[d], std[d],
  conv_w[num_filters, kernel_size], conv_b[num_filters],
  fc_w[num_filters, C], fc_b[C]  (all float32)"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
NUM_FILTERS = 16
KERNEL_SIZE = 5
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
SAMPLES = 600000  # max samples seen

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
    d = X.shape[1]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization on full training set
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0) + 1e-6
    Xn = (Xf - mean) / std  # (n, d)

    # Model parameters
    # conv: (num_filters, kernel_size)
    scale = math.sqrt(6.0 / (KERNEL_SIZE))
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * scale).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # fc: (num_filters, C)
    scale2 = math.sqrt(6.0 / NUM_FILTERS)
    fc_w = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * scale2).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    def softmax_grad(logits, labels):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return (probs / len(labels)).astype(np.float32)

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]          # (b, d)
            yb = y[idx]           # (b,)

            # Forward: conv -> ReLU -> max pool -> fc
            b = xb.shape[0]
            # Convolution valid: output length d - KERNEL_SIZE + 1
            out_len = d - KERNEL_SIZE + 1
            conv_out = np.zeros((b, NUM_FILTERS, out_len), np.float32)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    conv_out[:, f, :] += xb[:, k:k+out_len] * conv_w[f, k]
                conv_out[:, f, :] += conv_b[f]
            relu_out = np.maximum(conv_out, 0.0)
            pool_out = relu_out.max(axis=2)          # (b, NUM_FILTERS)
            logits = pool_out @ fc_w + fc_b          # (b, C)

            # Backward
            grad_logits = softmax_grad(logits, yb)   # (b, C)
            grad_fc_w = pool_out.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_w.T         # (b, NUM_FILTERS)

            # Backprop through max pool: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            for f in range(NUM_FILTERS):
                max_pos = relu_out[:, f, :].argmax(axis=1)
                for i in range(b):
                    grad_relu[i, f, max_pos[i]] = grad_pool[i, f]

            # Backprop through ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop through convolution
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0, 2))
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, k] = (xb[:, k:k+out_len] * grad_conv[:, f, :]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    conv_w, conv_b, fc_w, fc_b = params
    magic = 0x434F4E31  # "CON1"
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float conv_out[16][60];   // F x (d-K+1)
    float pool_out[16];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }
        // Convolution + ReLU
        int out_len = d - K + 1; // 60
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    acc += xn[t + kk] * w[kk];
                }
                conv_out[f][t] = acc > 0 ? acc : 0;
            }
        }
        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f][0];
            for (int t = 1; t < out_len; t++) if (conv_out[f][t] > mx) mx = conv_out[f][t];
            pool_out[f] = mx;
        }
        // Linear
        logits[0] = fc_b[0];
        logits[1] = fc_b[1];
        for (int f = 0; f < F; f++) {
            logits[0] += pool_out[f] * fc_w[f * C + 0];
            logits[1] += pool_out[f] * fc_w[f * C + 1];
        }
        // Argmax (first max wins)
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```