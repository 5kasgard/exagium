```hypothesis
Family: label-cnn1d – a tiny 1D CNN (16 filters, kernel 5, ReLU, global average pooling, linear output).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear model cannot capture well; a small convolutional layer learns shift-invariant detectors for these patterns while staying extremely lightweight.
Failure signal: If dev accuracy does not beat label-linear by at least 1 percentage point, the added complexity is not justified.
```
```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position normalization -> Conv1D(16 filters, kernel=5, padding='same') -> ReLU -> GlobalAvgPool -> Linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=20.
Weights format (little-endian):
  magic(0x434E4E31), d, conv_filters, kernel_size, num_classes
  mean[d](f32), inv_std[d](f32)
  conv_w[conv_filters][kernel_size](f32), conv_b[conv_filters](f32)
  linear_w[conv_filters][num_classes](f32), linear_b[num_classes](f32)
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 20
CONV_FILTERS, KERNEL_SIZE = 16, 5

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
    rng = np.random.default_rng(SEED)

    # Per-position normalization (mean, inv_std)
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    inv_std = 1.0 / std
    Xn = (Xf - mean) * inv_std  # (N, d)

    # Initialize weights
    # Conv: (filters, kernel_size)
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(CONV_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(CONV_FILTERS, np.float32)
    # Linear: (filters, C)
    linear_w = rng.normal(0, math.sqrt(2.0 / CONV_FILTERS), size=(CONV_FILTERS, C)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def conv_forward(x):  # x: (B, d) -> (B, d, F)
        B, d = x.shape
        out = np.zeros((B, d, CONV_FILTERS), np.float32)
        half = KERNEL_SIZE // 2
        for f in range(CONV_FILTERS):
            for k in range(KERNEL_SIZE):
                idx = np.arange(d) + k - half
                # zero padding
                val = np.where((idx >= 0) & (idx < d), x[:, idx], 0.0)
                out[:, :, f] += val * conv_w[f, k]
            out[:, :, f] += conv_b[f]
        return out

    def relu(x):
        return np.maximum(x, 0)

    def global_avg_pool(x):  # (B, d, F) -> (B, F)
        return x.mean(axis=1)

    def linear_forward(x):  # (B, F) -> (B, C)
        return x @ linear_w + linear_b

    def softmax_cross_entropy_grad(logits, y):  # logits (B, C), y (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B

    for epoch in range(EPOCHS):
        order = rng.permutation(len(Xn))
        for s in range(0, len(Xn), BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx]          # (B, d)
            yb = y[idx]           # (B,)

            # Forward
            conv_out = conv_forward(xb)          # (B, d, F)
            relu_out = relu(conv_out)
            pooled = global_avg_pool(relu_out)   # (B, F)
            logits = linear_forward(pooled)      # (B, C)

            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Backward linear
            g_linear_w = pooled.T @ g_logits + L2 * linear_w
            g_linear_b = g_logits.sum(axis=0)
            g_pooled = g_logits @ linear_w.T  # (B, F)

            # Backward pooling (avg)
            g_relu = g_pooled[:, None, :] / xb.shape[1]  # (B, 1, F) broadcast to (B, d, F)

            # Backward ReLU
            g_conv = g_relu * (conv_out > 0)

            # Backward conv
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            half = KERNEL_SIZE // 2
            for f in range(CONV_FILTERS):
                g_conv_b[f] = g_conv[:, :, f].sum()
                for k in range(KERNEL_SIZE):
                    idx_shift = np.arange(d) + k - half
                    x_shift = np.where((idx_shift >= 0) & (idx_shift < d), xb[:, idx_shift], 0.0)
                    g_conv_w[f, k] = (x_shift * g_conv[:, :, f]).sum()
            g_conv_w += L2 * conv_w

            grads = [g_conv_w, g_conv_b, g_linear_w, g_linear_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, CONV_FILTERS, KERNEL_SIZE, C)
    body = (
        mean.astype("<f4").tobytes() +
        inv_std.astype("<f4").tobytes() +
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
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   magic(0x434E4E31), d, conv_filters, kernel_size, num_classes
 *   mean[d](f32), inv_std[d](f32)
 *   conv_w[conv_filters][kernel_size](f32), conv_b[conv_filters](f32)
 *   linear_w[conv_filters][num_classes](f32), linear_b[num_classes](f32)
 */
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
    int32_t *hdr = (int32_t *)wb;
    if (nw < 20 || hdr[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], F = hdr[2], K = hdr[3], C = hdr[4];
    if (d <= 0 || F <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20
        + (long)d * 2 * 4
        + (long)F * K * 4
        + (long)F * 4
        + (long)F * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hdr + 5);
    const float *inv_std = mean + d;
    const float *conv_w = inv_std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *linear_w = conv_b + F;
    const float *linear_b = linear_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inorm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            inorm[j] = (xi[j] - mean[j]) * inv_std[j];
        }

        // Conv1D with zero padding (same)
        int half = K / 2;
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - half;
                    if (idx >= 0 && idx < d) sum += inorm[idx] * w[kk];
                }
                // ReLU
                conv_out[t * F + f] = sum > 0 ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * linear_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(inorm); free(conv_out); free(pooled); free(logits);
    free(wb); if (x) free(x);
    return 0;
}
```