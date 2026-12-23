```hypothesis
Family: label-cnn1d. A 1D CNN with 8 filters of kernel size 3, ReLU, global max pooling, and a linear head captures local temporal anomalies (spikes, level shifts, frequency changes) better than a linear model. The model is tiny (~178 float32 weights) and inference is fast (≈1500 multiply-adds/item). If dev accuracy does not exceed label-linear by ≥1%, the family is not justified.
```
```python
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 3  # filters, kernel size

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64
    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X_bytes.astype(np.float32) - mean) / std  # (n, d)

    # Initialize weights
    conv_weight = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_bias = np.zeros(F, dtype=np.float32)
    fc_weight = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    fc_bias = np.zeros(C, dtype=np.float32)

    params = [conv_weight, conv_bias, fc_weight, fc_bias]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X_norm.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx]  # (b, d)
            yy = y[idx]
            b = x.shape[0]

            # Pad for convolution (padding=1)
            x_pad = np.zeros((b, d + 2), dtype=np.float32)
            x_pad[:, 1:-1] = x
            # im2col: (b, d, K)
            windows = sliding_window_view(x_pad, window_shape=K, axis=1)  # (b, d, K)
            windows_flat = windows.reshape(b * d, K)  # (b*d, K)

            # Convolution
            conv_flat = windows_flat @ conv_weight.T + conv_bias  # (b*d, F)
            conv_out = conv_flat.reshape(b, d, F)
            relu_out = np.maximum(conv_out, 0)

            # Global max pooling
            pool_out = relu_out.max(axis=1)  # (b, F)
            max_indices = relu_out.argmax(axis=1)  # (b, F)

            # Linear
            logits = pool_out @ fc_weight + fc_bias  # (b, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(b), yy] -= 1.0
            grad_logits /= b

            # Backprop linear
            grad_fc_weight = pool_out.T @ grad_logits + L2 * fc_weight
            grad_fc_bias = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_weight.T  # (b, F)

            # Backprop max pooling
            grad_relu = np.zeros_like(relu_out)
            grad_relu[np.arange(b)[:, None], max_indices, np.arange(F)] = grad_pool

            # Backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)
            grad_conv_flat = grad_conv.reshape(b * d, F)

            # Backprop convolution (only weights, no input gradient needed)
            grad_conv_weight = windows_flat.T @ grad_conv_flat  # (K, F)
            grad_conv_weight = grad_conv_weight.T + L2 * conv_weight  # (F, K)
            grad_conv_bias = grad_conv_flat.sum(axis=0)

            # Adam update
            grads = [grad_conv_weight, grad_conv_bias, grad_fc_weight, grad_fc_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<5i", magic, d, C, F, K)
    out = header
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_weight.astype("<f4").tobytes()
    out += conv_bias.astype("<f4").tobytes()
    out += fc_weight.astype("<f4").tobytes()
    out += fc_bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 20 + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(hd + 5);
    float *std = mean + d;
    float *conv_weight = std + d;
    float *conv_bias = conv_weight + (long)F * K;
    float *fc_weight = conv_bias + F;
    float *fc_bias = fc_weight + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float norm[64];
    float pool_out[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int j = 0; j < d; j++) {
                float sum = conv_bias[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    sum += val * conv_weight[(long)f * K + kk];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > max_val) max_val = relu;
            }
            pool_out[f] = max_val;
        }

        for (int c = 0; c < C; c++) {
            float sum = fc_bias[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * fc_weight[(long)f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```