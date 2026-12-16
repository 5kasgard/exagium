```hypothesis
Family: label-cnn1d. A 1D convolutional network with global average pooling captures local temporal patterns (spikes, frequency changes) better than per-position linear models. The anomalies are local in time, so convolution with small kernels can detect them. If dev accuracy does not exceed label-linear by at least 1%, the family fails.
```

```python
"""1D CNN family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d (F filters, kernel K, ReLU) -> GlobalAvgPool -> Linear (C).
Adam lr 1e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000 / n))."""
import json, math, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

F, K = 16, 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Compute per-position mean and std on training set
    X_f64 = X.astype(np.float64)
    mean = X_f64.mean(axis=0)
    std = X_f64.std(axis=0)
    std[std == 0] = 1.0
    # Normalize
    X_norm = (X_f64 - mean) / std
    X_norm = X_norm.astype(np.float32)

    # Initialize weights
    # conv_weight: (F, K)
    conv_weight = (rng.uniform(-1, 1, (F, K)) * np.sqrt(2.0 / K)).astype(np.float32)  # He init
    conv_bias = np.zeros(F, np.float32)
    # fc_weight: (F, C)
    fc_weight = (rng.uniform(-1, 1, (F, C)) * np.sqrt(6.0 / (F + C))).astype(np.float32)  # Xavier
    fc_bias = np.zeros(C, np.float32)

    params = [conv_weight, conv_bias, fc_weight, fc_bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute number of epochs
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    d_out = d - K + 1

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]  # (batch, d)
            yy = y[idx]
            bsz = x.shape[0]

            # Forward
            # Conv: (batch, d_out, F)
            patches = sliding_window_view(x, K, axis=1)  # (batch, d_out, K)
            conv_out = patches @ conv_weight.T + conv_bias  # (batch, d_out, F)
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling: (batch, F)
            pooled = relu_out.mean(axis=1)
            # Linear: (batch, C)
            logits = pooled @ fc_weight + fc_bias

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_logits = (probs / bsz).astype(np.float32)  # (batch, C)

            # Backward linear
            grad_fc_weight = pooled.T @ grad_logits + L2 * fc_weight  # (F, C)
            grad_fc_bias = grad_logits.sum(axis=0)  # (C,)
            grad_pooled = grad_logits @ fc_weight.T  # (batch, F)

            # Backward pooling: distribute gradient equally over d_out positions
            grad_relu = grad_pooled[:, None, :] / d_out  # (batch, 1, F) -> broadcast to (batch, d_out, F)

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)  # (batch, d_out, F)

            # Backward conv
            # grad_conv_weight: (F, K)
            patches_flat = patches.reshape(-1, K)
            grad_conv_flat = grad_conv.reshape(-1, F)
            grad_conv_weight = patches_flat.T @ grad_conv_flat + L2 * conv_weight  # (K, F)
            grad_conv_weight = grad_conv_weight.T
            grad_conv_bias = grad_conv.sum(axis=(0, 1))  # (F,)

            # Adam update
            grads = [grad_conv_weight, grad_conv_bias, grad_fc_weight, grad_fc_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434E4E31  # 'CNN1' little-endian
    out = struct.pack('<5i', magic, d, F, K, C)
    out += mean.astype('<f4').tobytes()
    out += std.astype('<f4').tobytes()
    out += conv_weight.astype('<f4').tobytes()
    out += conv_bias.astype('<f4').tobytes()
    out += fc_weight.astype('<f4').tobytes()
    out += fc_bias.astype('<f4').tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* 1D CNN family for label tasks: ./infer weights.bin in.rec N */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int d_out = d - K + 1;
    long expected = 20 + (long)d*4 + (long)d*4 + (long)F*K*4 + (long)F*4 + (long)F*C*4 + (long)C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(hd + 5);
    float *std = mean + d;
    float *conv_weight = (float *)(std + d);
    float *conv_bias = conv_weight + (long)F * K;
    float *fc_weight = conv_bias + F;
    float *fc_bias = fc_weight + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input = malloc(d * sizeof(float));
    float *pool_sum = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) {
            input[j] = (xi[j] - mean[j]) / std[j];
        }
        // Conv + ReLU + accumulate for global average pooling
        for (int f = 0; f < F; f++) {
            pool_sum[f] = 0.0f;
        }
        for (int p = 0; p < d_out; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_bias[f];
                const float *w = conv_weight + (long)f * K;
                for (int kk = 0; kk < K; kk++) {
                    sum += input[p + kk] * w[kk];
                }
                if (sum > 0.0f) pool_sum[f] += sum;
            }
        }
        // Average pooling
        for (int f = 0; f < F; f++) {
            pool_sum[f] /= d_out;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            scores[c] = fc_bias[c];
        }
        for (int f = 0; f < F; f++) {
            const float *w = fc_weight + (long)f * C;
            for (int c = 0; c < C; c++) {
                scores[c] += pool_sum[f] * w[c];
            }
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