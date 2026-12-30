```hypothesis
Family: label-cnn1d (1D convolutional network with byte embeddings).
Why: Anomalies are local spikes (detectable by small kernels) and frequency changes (need multi-scale temporal context). A CNN with kernel size 5 captures local patterns; global average pooling aggregates across the 64-sample window. Learned byte embeddings give nonlinear per-value features. The model has ~3k parameters and ~5k MACs/item, far lighter than MLPs but richer than linear.
Failure: If dev accuracy does not exceed label-linear (or matches it with higher latency), the hypothesis is false.
```

```python
"""label-cnn1d: 1D CNN with byte embeddings for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: embed(256->8) -> conv1d(16 filters, kernel=5, padding=2) -> ReLU
-> global avg pool -> linear(2). Trained with Adam (lr=3e-3, L2=1e-4)."""
import json, math, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Hyperparameters
EMB_DIM = 8
N_FILTERS = 16
KERNEL_SIZE = 5
PADDING = KERNEL_SIZE // 2  # 2 for same padding
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x434E4E31  # 'CNN1' little-endian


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
    C = card["classes"]
    d = X.shape[1]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Parameters (float32)
    emb = (rng.uniform(-1, 1, (256, EMB_DIM)) * math.sqrt(6.0 / (256 + EMB_DIM))).astype(np.float32)
    fan_in = EMB_DIM * KERNEL_SIZE
    conv_w = (rng.uniform(-1, 1, (N_FILTERS, fan_in)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    fc_w = (rng.uniform(-1, 1, (N_FILTERS, C)) * math.sqrt(6.0 / N_FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 64)
            yb = y[idx]          # (B,)

            # Forward
            # Embedding lookup: (B, 64, EMB_DIM)
            x_emb = emb[xb]      # fancy indexing works

            # Pad time dimension
            x_pad = np.pad(x_emb, ((0, 0), (PADDING, PADDING), (0, 0)), mode='constant')
            # Sliding windows: (B, 64, KERNEL_SIZE, EMB_DIM)
            patches = sliding_window_view(x_pad, window_shape=(KERNEL_SIZE,), axis=1)
            # Reshape to (B, 64, KERNEL_SIZE*EMB_DIM)
            patches_flat = patches.reshape(xb.shape[0], d, -1)

            # Convolution: (B, 64, N_FILTERS)
            conv_out = patches_flat @ conv_w.T + conv_b
            # ReLU
            relu_out = np.maximum(conv_out, 0)

            # Global average pooling: (B, N_FILTERS)
            pooled = relu_out.mean(axis=1)

            # Linear
            logits = pooled @ fc_w + fc_b  # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)

            # Backprop
            # fc_w, fc_b
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)

            # pooled gradient
            grad_pooled = grad_logits @ fc_w.T  # (B, N_FILTERS)

            # ReLU gradient
            grad_relu = grad_pooled[:, None, :] / d  # (B, 1, N_FILTERS) broadcast over time
            grad_relu = grad_relu * (conv_out > 0).astype(np.float32)  # (B, 64, N_FILTERS)

            # conv_w, conv_b
            grad_conv_w = np.einsum('bij,bik->jk', grad_relu, patches_flat) + L2 * conv_w
            grad_conv_b = grad_relu.sum(axis=(0, 1))

            # patches_flat gradient
            grad_patches = grad_relu @ conv_w  # (B, 64, KERNEL_SIZE*EMB_DIM)

            # Reshape back to patches
            grad_patches_3d = grad_patches.reshape(xb.shape[0], d, KERNEL_SIZE, EMB_DIM)

            # Gradient w.r.t padded embeddings: accumulate over windows
            grad_x_pad = np.zeros_like(x_pad)
            for i in range(KERNEL_SIZE):
                grad_x_pad[:, i:i+d, :] += grad_patches_3d[:, :, i, :]

            # Remove padding
            grad_x_emb = grad_x_pad[:, PADDING:PADDING+d, :]  # (B, 64, EMB_DIM)

            # Embedding gradient: accumulate over batch and positions
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb, grad_x_emb)
            grad_emb += L2 * emb

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t = epoch * (n // BATCH + 1) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    # Order: emb (256,8), conv_w (16,40), conv_b (16), fc_w (16,2), fc_b (2)
    out = struct.pack("<5i", MAGIC, d, EMB_DIM, N_FILTERS, KERNEL_SIZE)
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    int d = hd[1], EMB_DIM = hd[2], N_FILTERS = hd[3], KERNEL_SIZE = hd[4];
    int PADDING = KERNEL_SIZE / 2;
    if (d != 64) { fprintf(stderr, "unexpected input bytes %d\n", d); return 3; }
    long expected = 20L + 4L * (256L * EMB_DIM + (long)N_FILTERS * EMB_DIM * KERNEL_SIZE + N_FILTERS + (long)N_FILTERS * 2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *conv_w = emb + 256 * EMB_DIM;
    const float *conv_b = conv_w + (long)N_FILTERS * EMB_DIM * KERNEL_SIZE;
    const float *fc_w = conv_b + N_FILTERS;
    const float *fc_b = fc_w + (long)N_FILTERS * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedded input: 64 x EMB_DIM
        float x_emb[64][8]; // EMB_DIM=8 max, but use constant for stack
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * EMB_DIM;
            for (int c = 0; c < EMB_DIM; c++) x_emb[t][c] = e[c];
        }

        // Convolution + ReLU + accumulate for global average pooling
        float filter_sum[16] = {0}; // N_FILTERS=16
        for (int f = 0; f < N_FILTERS; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) {
                float val = conv_b[f];
                for (int ki = 0; ki < KERNEL_SIZE; ki++) {
                    int ti = t + ki - PADDING;
                    if (ti >= 0 && ti < d) {
                        const float *kw = conv_w + (f * EMB_DIM * KERNEL_SIZE + ki * EMB_DIM);
                        for (int c = 0; c < EMB_DIM; c++) {
                            val += x_emb[ti][c] * kw[c];
                        }
                    }
                }
                if (val > 0.0f) sum += val;
            }
            filter_sum[f] = sum / d; // global average pooling
        }

        // Linear layer
        float logits[2] = {fc_b[0], fc_b[1]};
        for (int f = 0; f < N_FILTERS; f++) {
            float v = filter_sum[f];
            logits[0] += v * fc_w[f * 2 + 0];
            logits[1] += v * fc_w[f * 2 + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```