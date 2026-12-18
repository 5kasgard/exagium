```hypothesis
Family: label-conv1d – a tiny 1D CNN (8 filters, kernel 3, ReLU, global max‑pool, linear output).  
Why: anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a per‑byte linear model cannot capture; a small convolutional layer detects these patterns with minimal parameters.  
Failure signal: dev accuracy does not beat label‑linear by ≥1 % (or matches it at higher CPU cost).
```

```python
"""label-conv1d: tiny 1D CNN for fixed‑size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (d=64) -> per‑position z‑score -> Conv1D(8 filters, kernel=3, stride=1, no padding) -> ReLU
-> GlobalMaxPool (over 62 positions) -> Linear(2) -> logits.
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1, deterministic.
Weights file: magic 0x434E5631, d, num_filters, kernel_size, C;
float32 mean[d], std[d], conv_w[num_filters][kernel_size], conv_b[num_filters], fc_w[num_filters][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
NUM_FILTERS = 8
KERNEL_SIZE = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per‑position z‑score normalization (store mean/std for inference)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std  # (n, d)

    # Initialize parameters
    # Conv weights: (num_filters, kernel_size)
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # FC weights: (num_filters, C)
    fc_w = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    def softmax_grad(logits, y_idx):
        # logits: (batch, C), y_idx: (batch,)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (b, d)
            yy = y[idx]              # (b,)

            # Forward
            b = x.shape[0]
            # Conv1D: (b, d) -> (b, num_filters, d - KERNEL_SIZE + 1)
            conv_out = np.zeros((b, NUM_FILTERS, d - KERNEL_SIZE + 1), np.float32)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    conv_out[:, f, :] += x[:, k:k + conv_out.shape[2]] * conv_w[f, k]
            conv_out += conv_b.reshape(1, -1, 1)
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pool over time
            pool_out = relu_out.max(axis=2)  # (b, num_filters)
            # FC
            logits = pool_out @ fc_w + fc_b  # (b, C)

            # Loss gradient
            g = softmax_grad(logits, yy)     # (b, C)

            # Backprop
            # FC gradients
            grad_fc_w = pool_out.T @ g + L2 * fc_w
            grad_fc_b = g.sum(axis=0)

            # Pooling gradient: only max positions get gradient
            grad_pool = g @ fc_w.T            # (b, num_filters)
            # ReLU gradient
            grad_relu = grad_pool[:, :, None] * (conv_out > 0)  # (b, num_filters, time)

            # Conv gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_relu.sum(axis=(0, 2))
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, k] = (x[:, k:k + conv_out.shape[2]] * grad_relu[:, f, :]).sum() + L2 * conv_w[f, k]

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
    magic = 0x434E5631  # 'CNV1'
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (
        mean.tobytes() +
        std.tobytes() +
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
 * Each input record is d bytes (d=64); output is one byte (class index 0 or 1).
 * Weights format: magic 0x434E5631, int32 d, num_filters, kernel_size, C;
 * float32 mean[d], std[d], conv_w[num_filters][kernel_size], conv_b[num_filters],
 * fc_w[num_filters][C], fc_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || num_filters != 8 || kernel_size != 3 || C != 2) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }
    long expected = 20L + 4L * (2L * d + (long)num_filters * kernel_size + num_filters + (long)num_filters * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)num_filters * kernel_size;
    const float *fc_w = conv_b + num_filters;
    const float *fc_b = fc_w + (long)num_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(num_filters * (d - kernel_size + 1) * sizeof(float));
    float *pool_out = malloc(num_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D + ReLU
        int out_len = d - kernel_size + 1;
        for (int f = 0; f < num_filters; f++) {
            float bias = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float sum = bias;
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += x_norm[t + kk] * conv_w[f * kernel_size + kk];
                }
                conv_out[f * out_len + t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int f = 0; f < num_filters; f++) {
            float mx = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float v = conv_out[f * out_len + t];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pool_out[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    return 0;
}
```