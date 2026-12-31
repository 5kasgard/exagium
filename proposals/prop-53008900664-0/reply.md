```hypothesis
A tiny 1D convolutional network (TCN) with one conv layer (8 filters, kernel 3), global max pooling, and a linear classifier. It captures local temporal patterns (spikes, frequency shifts) that per-byte linear models miss, while having only ~50 parameters for extremely fast inference. If dev accuracy does not exceed label-linear (~0.9695), the hypothesis fails.
```

```python
"""Tiny 1D CNN for anomaly detection: one conv layer (8 filters, kernel 3), global max pooling, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Exports weights as float32 binary."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
NUM_FILTERS = 8
KERNEL_SIZE = 3

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)
    # Conv weights: (num_filters, kernel_size)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # FC weights: (num_filters, C)
    W_fc = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (B, d)
        B = x.shape[0]
        # Conv + ReLU: (B, num_filters, d - KERNEL_SIZE + 1)
        conv_out = np.zeros((B, NUM_FILTERS, d - KERNEL_SIZE + 1), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, f, :] += x[:, k:k + conv_out.shape[2]] * W_conv[f, k]
            conv_out[:, f, :] += b_conv[f]
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling: (B, num_filters)
        pooled = conv_out.max(axis=2)
        # FC: (B, C)
        logits = pooled @ W_fc + b_fc
        return logits, pooled, conv_out

    def loss_grad(logits, y):
        # logits: (B, C), y: (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B  # (B, C)

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xf[idx], y[idx]
            logits, pooled, conv_out = forward(xb)
            g_logits = loss_grad(logits, yb)  # (B, C)

            # FC gradients
            g_W_fc = pooled.T @ g_logits + L2 * W_fc
            g_b_fc = g_logits.sum(axis=0)
            # Pooled gradients
            g_pooled = g_logits @ W_fc.T  # (B, num_filters)

            # Backprop through max pooling
            g_conv_out = np.zeros_like(conv_out)
            for f in range(NUM_FILTERS):
                # For each filter, find max positions per batch
                max_pos = conv_out[:, f, :].argmax(axis=1)
                for b in range(xb.shape[0]):
                    g_conv_out[b, f, max_pos[b]] = g_pooled[b, f]

            # ReLU mask
            g_conv_out *= (conv_out > 0)

            # Conv gradients
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                g_b_conv[f] = g_conv_out[:, f, :].sum()
                for k in range(KERNEL_SIZE):
                    # g_W_conv[f, k] = sum_{b, pos} g_conv_out[b, f, pos] * xb[b, pos + k]
                    g_W_conv[f, k] = np.sum(g_conv_out[:, f, :] * xb[:, k:k + g_conv_out.shape[2]])
            g_W_conv += L2 * W_conv

            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, KERNEL_SIZE, NUM_FILTERS, C)
    body = (W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Tiny 1D CNN inference: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + (size_t)F*K*4 + (size_t)F*4 + (size_t)F*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float input[64];
    float conv_out[8][62];
    float pooled[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++)
            input[j] = (xi[j] - 127.5f) / 127.5f;

        for (int f = 0; f < F; f++) {
            for (int p = 0; p < d - K + 1; p++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++)
                    sum += input[p + kk] * W_conv[f * K + kk];
                conv_out[f][p] = sum > 0.0f ? sum : 0.0f;
            }
        }

        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f][0];
            for (int p = 1; p < d - K + 1; p++)
                if (conv_out[f][p] > maxv) maxv = conv_out[f][p];
            pooled[f] = maxv;
        }

        scores[0] = b_fc[0]; scores[1] = b_fc[1];
        for (int f = 0; f < F; f++) {
            scores[0] += pooled[f] * W_fc[f * C + 0];
            scores[1] += pooled[f] * W_fc[f * C + 1];
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```