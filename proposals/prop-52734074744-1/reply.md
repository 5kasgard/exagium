```hypothesis
Family: label-tinycnn. A tiny 1D CNN with 8 filters of kernel size 3, global average pooling, and a linear head. The convolution captures local spike and frequency-change patterns in the 64-sample windows better than a linear model, while global pooling keeps inference extremely cheap (~2k FLOPs/item). If dev accuracy does not exceed label-linear by >0.5%, the architecture is too weak for this task.
```

```python
"""label-tinycnn: tiny 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only.
Architecture: per-position z-score -> 1D conv (8 filters, kernel 3, padding=1, ReLU)
-> global average pooling -> linear (2 classes). Adam lr=1e-3, L2=1e-4, batch=64, epochs=50."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
NUM_FILTERS, KERNEL_SIZE = 8, 3
MAGIC = 0x54494E59  # "YNIT" little-endian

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position normalization on all training data
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std

    # He initialization
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    linear_w = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C))).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # sliding window view for convolution (padding=1)
    from numpy.lib.stride_tricks import sliding_window_view

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)

            # forward
            x_pad = np.pad(x, ((0,0),(1,1)), mode='constant')  # (B, d+2)
            windows = sliding_window_view(x_pad, KERNEL_SIZE, axis=1)  # (B, d, 3)
            conv_out = np.einsum('bik,kf->bif', windows, conv_w) + conv_b  # (B, d, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)  # (B, F)
            logits = pool_out @ linear_w + linear_b  # (B, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            d_logits = probs / len(yy)  # (B, C)

            # backward
            d_linear_w = pool_out.T @ d_logits + L2 * linear_w
            d_linear_b = d_logits.sum(axis=0)
            d_pool = d_logits @ linear_w.T  # (B, F)

            d_relu = (d_pool[:, np.newaxis, :] / d) * (relu_out > 0)  # (B, d, F)
            d_conv_w = np.einsum('bik,bif->kf', windows, d_relu) + L2 * conv_w
            d_conv_b = d_relu.sum(axis=(0,1))
            d_windows = np.einsum('bif,kf->bik', d_relu, conv_w)  # (B, d, 3)

            d_x_pad = np.zeros_like(x_pad)
            for k in range(KERNEL_SIZE):
                d_x_pad[:, k:k+d] += d_windows[:, :, k]
            # gradient w.r.t normalized input (not needed further)

            grads = [d_conv_w, d_conv_b, d_linear_w, d_linear_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    # header: magic, d, NUM_FILTERS, KERNEL_SIZE, C
    header = struct.pack("<5i", MAGIC, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        linear_w.astype("<f4").tobytes() +
        linear_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * 1D CNN: 8 filters, kernel 3, padding=1, ReLU, global average pooling, linear 2-class.
 * Weights layout (little-endian):
 *   uint32_t magic=0x54494E59, d, num_filters, kernel_size, num_classes
 *   float32 mean[d], std[d], conv_w[num_filters*kernel_size], conv_b[num_filters],
 *          linear_w[num_filters*num_classes], linear_b[num_classes] */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x54494E59) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + 4 * (2*d + F*K + F + F*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *linear_w = conv_b + F;
    const float *linear_b = linear_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // convolution with padding=1
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int p = 0; p < d; p++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - 1;
                    if (idx >= 0 && idx < d) acc += xn[idx] * w[kk];
                }
                conv_out[p * F + f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += conv_out[p * F + f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = linear_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * linear_w[f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```