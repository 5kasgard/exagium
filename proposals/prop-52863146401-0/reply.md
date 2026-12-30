```hypothesis
Family: label-tinycnn. A tiny 1D CNN (8 filters, kernel 5, global max pooling, linear) captures local anomalies (spikes, frequency shifts) better than linear models. With ~500 parameters it stays fast: ~3k ops/item. If dev accuracy < 0.975 or instructions > 10k, the hypothesis fails.
```

```python
"""Tiny 1D CNN for anomaly detection: 8 filters, kernel 5, global max pooling, linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
NUM_FILTERS, KERNEL_SIZE = 8, 5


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
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Decode quantized bytes to float: (x/255)*8 - 4
    X = (X_bytes.astype(np.float32) * (8.0 / 255.0)) - 4.0

    rng = np.random.default_rng(SEED)

    # He initialization
    W_conv = (rng.standard_normal((NUM_FILTERS, KERNEL_SIZE), dtype=np.float32)
              * math.sqrt(2.0 / KERNEL_SIZE))
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)
    W_lin = (rng.standard_normal((C, NUM_FILTERS), dtype=np.float32)
             * math.sqrt(2.0 / NUM_FILTERS))
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute sliding windows for all data (n, 60, 5)
    X_win = sliding_window_view(X, window_shape=KERNEL_SIZE, axis=1)  # (n, 60, 5)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_win = X_win[idx]                 # (B, 60, 5)
            yy = y[idx]                        # (B,)

            # Forward
            conv_out = np.matmul(x_win, W_conv.T) + b_conv   # (B, 60, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)                  # (B, F)
            logits = np.matmul(pool_out, W_lin.T) + b_lin    # (B, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)   # (B, C)

            # Backward linear
            grad_W_lin = grad_logits.T @ pool_out + L2 * W_lin   # (C, F)
            grad_b_lin = grad_logits.sum(axis=0)                 # (C,)
            grad_pool = grad_logits @ W_lin                      # (B, F)

            # Backward pooling (max)
            grad_relu = np.zeros_like(relu_out)                  # (B, 60, F)
            max_indices = relu_out.argmax(axis=1)                # (B, F)
            for b in range(len(yy)):
                for f in range(NUM_FILTERS):
                    grad_relu[b, max_indices[b, f], f] = grad_pool[b, f]

            # Backward ReLU
            grad_relu[relu_out == 0] = 0

            # Backward conv
            grad_W_conv = np.einsum('bij,bif->jf', x_win, grad_relu) + L2 * W_conv  # (F, 5)
            grad_b_conv = grad_relu.sum(axis=(0, 1))                                 # (F,)

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20L + 4L * ((long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64];
    float conv_out[60];
    float pool_out[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Decode bytes to float
        for (int j = 0; j < d; j++) xf[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        // Convolution + ReLU, track max per filter
        for (int f = 0; f < F; f++) pool_out[f] = -1e30f;
        for (int t = 0; t <= d - K; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                const float *w = W_conv + (long)f * K;
                for (int kk = 0; kk < K; kk++) sum += xf[t + kk] * w[kk];
                if (sum < 0) sum = 0;
                if (sum > pool_out[f]) pool_out[f] = sum;
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_lin[(long)c * F + f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```