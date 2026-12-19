```hypothesis
Family: label-tinycnn (tiny 1D CNN with 2 filters, kernel 3, global max pooling, linear head).
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a small CNN captures translation-invariant features better than a linear model on raw bytes, while remaining extremely fast at inference (≈400 multiply-adds per item).
Failure: If dev accuracy does not exceed label-linear by >0.5% or inference cost exceeds 2× label-linear, the family is not justified.
```

```python
"""label-tinycnn: tiny 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input 64 (z-scored per byte) -> Conv1d(2 filters, kernel=3, padding=1) -> ReLU
-> GlobalMaxPool -> Linear(2) -> 2-class logits.
Training: Adam, lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Export: magic 0x54434E31, d, num_filters, kernel_size, C; float32 mean[d], std[d],
conv_w[num_filters][kernel_size], conv_b[num_filters], lin_w[2][2], lin_b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS, KERNEL_SIZE = 2, 3
PADDING = 1  # padding=1 to keep length 64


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
    rng = np.random.default_rng(SEED)

    # Per-byte z-scoring (ordinal only per card)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)  # (n, d)

    n = X_norm.shape[0]
    # Parameters
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    lin_w = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):  # x: (batch, d)
        # Conv1d with padding=1
        batch = x.shape[0]
        # Pad: (batch, d+2)
        x_pad = np.zeros((batch, d + 2), np.float32)
        x_pad[:, 1:-1] = x
        # Convolution: for each filter, slide kernel
        conv_out = np.zeros((batch, d, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            w = conv_w[f]
            for i in range(d):
                conv_out[:, i, f] = (x_pad[:, i:i+3] @ w) + conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling over time (axis=1)
        pooled = conv_out.max(axis=1)  # (batch, NUM_FILTERS)
        # Linear
        logits = pooled @ lin_w + lin_b  # (batch, C)
        return logits, pooled, conv_out

    def softmax_cross_entropy_grad(logits, y):
        # logits: (batch, C), y: (batch,)
        batch = logits.shape[0]
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(batch), y] -= 1.0
        return probs / batch  # dL/dlogits

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch, y_batch = X_norm[idx], y[idx]
            logits, pooled, conv_out = forward(x_batch)
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)  # (batch, C)

            # Linear gradients
            grad_lin_w = pooled.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)

            # Backprop through pooling: grad_pooled = grad_logits @ lin_w.T
            grad_pooled = grad_logits @ lin_w.T  # (batch, NUM_FILTERS)

            # Backprop through max pooling: route gradient to max positions
            grad_conv_out = np.zeros_like(conv_out)
            for f in range(NUM_FILTERS):
                max_pos = conv_out[:, :, f].argmax(axis=1)
                for b in range(grad_pooled.shape[0]):
                    grad_conv_out[b, max_pos[b], f] = grad_pooled[b, f]

            # Backprop through ReLU
            grad_conv_out[conv_out <= 0] = 0.0

            # Conv gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            x_pad = np.zeros((x_batch.shape[0], d + 2), np.float32)
            x_pad[:, 1:-1] = x_batch
            for f in range(NUM_FILTERS):
                for i in range(d):
                    grad_conv_w[f] += (x_pad[:, i:i+3].T @ grad_conv_out[:, i, f])
                grad_conv_b[f] = grad_conv_out[:, :, f].sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (mean.tobytes() + std.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1).
 * Weight format (little-endian):
 *   int32 magic=0x54434E31, d, num_filters, kernel_size, C
 *   float32 mean[d], std[d]
 *   float32 conv_w[num_filters][kernel_size], conv_b[num_filters]
 *   float32 lin_w[num_filters][C], lin_b[C] */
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
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || num_filters != 2 || kernel_size != 3 || C != 2) {
        fprintf(stderr, "unexpected architecture dims\n"); return 3;
    }
    long expected = 20 + 4L * (2L * d + num_filters * kernel_size + num_filters + num_filters * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + num_filters * kernel_size;
    const float *lin_w = conv_b + num_filters;
    const float *lin_b = lin_w + num_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float conv_out[64][2];  // max 64 positions, 2 filters
    float pooled[2];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d with padding=1 (zero pad)
        for (int f = 0; f < num_filters; f++) {
            const float *w = conv_w + f * kernel_size;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = t - 1 + kk;  // padding=1
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    sum += val * w[kk];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global max pooling
        for (int f = 0; f < num_filters; f++) {
            float maxv = conv_out[0][f];
            for (int t = 1; t < d; t++) if (conv_out[t][f] > maxv) maxv = conv_out[t][f];
            pooled[f] = maxv;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < num_filters; f++) sum += pooled[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```