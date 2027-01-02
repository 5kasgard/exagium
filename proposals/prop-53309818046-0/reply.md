```hypothesis
Family: label-conv1d. A 1D convolutional network with per-position normalization, one conv layer (kernel=7, 16 filters), ReLU, global average pooling, and a linear classifier. This should capture local anomalies (spikes) and global shifts (frequency changes) better than per-position linear models, while staying very small (~1KB weights) and fast (few hundred multiply-adds per item). If dev accuracy does not exceed label-linear, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
F = 16          # number of filters
K = 7           # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100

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
    N, d = X_bytes.shape
    assert d == 64
    C = card["classes"]
    assert C == 2

    # Per-position normalization on all training data
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.maximum(std, 1e-6)
    X_norm = (X - mean) / std
    X_norm = X_norm.astype(np.float32)
    mean = mean.astype(np.float32)
    std = std.astype(np.float32)

    # Fixed shuffle for deterministic minibatches
    rng = np.random.default_rng(SEED)
    idx = np.arange(N)
    rng.shuffle(idx)
    X_norm = X_norm[idx]
    y = y[idx]

    # Initialize weights
    scale = math.sqrt(2.0 / K)  # He init for ReLU
    conv_w = rng.normal(0, scale, size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    fc_w = rng.normal(0, math.sqrt(1.0 / F), size=(C, F)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    # Adam state
    m_conv_w, v_conv_w = np.zeros_like(conv_w), np.zeros_like(conv_w)
    m_conv_b, v_conv_b = np.zeros_like(conv_b), np.zeros_like(conv_b)
    m_fc_w, v_fc_w = np.zeros_like(fc_w), np.zeros_like(fc_w)
    m_fc_b, v_fc_b = np.zeros_like(fc_b), np.zeros_like(fc_b)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    out_len = d - K + 1

    for epoch in range(EPOCHS):
        for start in range(0, N, BATCH):
            end = min(start + BATCH, N)
            x_batch = X_norm[start:end]
            y_batch = y[start:end]
            B = x_batch.shape[0]

            # Forward: conv1d -> ReLU -> global avg pool -> linear
            x_col = np.lib.stride_tricks.sliding_window_view(x_batch, K, axis=1)  # (B, out_len, K)
            conv_out = np.dot(x_col, conv_w.T) + conv_b          # (B, out_len, F)
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.mean(axis=1)                       # (B, F)
            logits = np.dot(pooled, fc_w.T) + fc_b               # (B, C)

            # Loss gradient (cross-entropy)
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            # Backprop
            grad_fc_w = np.dot(grad_logits.T, pooled) + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0) + L2 * fc_b

            grad_pooled = np.dot(grad_logits, fc_w)              # (B, F)
            grad_relu = grad_pooled[:, None, :] / out_len        # (B, out_len, F)
            grad_relu *= (conv_out > 0)

            grad_conv_w = np.einsum('blf,blk->fk', grad_relu, x_col) + L2 * conv_w
            grad_conv_b = grad_relu.sum(axis=(0,1)) + L2 * conv_b

            # Adam update
            t += 1
            for param, grad, m, v in [
                (conv_w, grad_conv_w, m_conv_w, v_conv_w),
                (conv_b, grad_conv_b, m_conv_b, v_conv_b),
                (fc_w, grad_fc_w, m_fc_w, v_fc_w),
                (fc_b, grad_fc_b, m_fc_b, v_fc_b)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    MAGIC = 0x434F4E56  # "CONV"
    header = struct.pack("<5i", MAGIC, d, F, K, C)
    out = header
    out += mean.tobytes()
    out += std.tobytes()
    out += conv_w.tobytes()
    out += conv_b.tobytes()
    out += fc_w.tobytes()
    out += fc_b.tobytes()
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F <= 0 || K <= 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *pool_sum = malloc(F * sizeof(float));
    float *pool_avg = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    int out_len = d - K + 1;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D + ReLU + global average pooling
        for (int f = 0; f < F; f++) pool_sum[f] = 0.0f;
        for (int p = 0; p < out_len; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += x_norm[p + kk] * conv_w[f * K + kk];
                }
                if (sum > 0.0f) pool_sum[f] += sum;
            }
        }
        for (int f = 0; f < F; f++) pool_avg[f] = pool_sum[f] / out_len;

        // Linear classifier
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < F; f++) s += pool_avg[f] * fc_w[c * F + f];
            scores[c] = s;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x); free(x_norm); free(pool_sum); free(pool_avg); free(scores);
    return 0;
}
```