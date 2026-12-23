```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 5, ReLU, global max‑pool, linear head) with per‑position input normalization. Weight sharing and max‑pooling give translation invariance, crucial for anomalies (spike, level shift, frequency change) that appear at random positions in the 64‑sample window. The non‑linear ReLU allows detecting deviations from the sinusoidal baseline. If dev accuracy does not exceed label‑linear by ≥1 pp, the hypothesis fails.
```
```python
"""label-conv1d: 1D CNN for fixed‑size byte sequences (anomaly detection).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 100
NUM_FILTERS = 8
KERNEL_SIZE = 5
C = 2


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
    n, d = X_bytes.shape
    assert d == 64

    # Per‑position normalization on all training data
    X_float = X_bytes.astype(np.float32)
    mean = X_float.mean(axis=0)
    std = X_float.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_float - mean) / std

    rng = np.random.default_rng(SEED)
    # He init for conv
    conv_w = rng.normal(0, np.sqrt(2.0 / KERNEL_SIZE), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    # Xavier init for dense
    dense_w = rng.uniform(-np.sqrt(6.0 / (NUM_FILTERS + C)), np.sqrt(6.0 / (NUM_FILTERS + C)), size=(NUM_FILTERS, C)).astype(np.float32)
    dense_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    out_len = d - KERNEL_SIZE + 1  # 60

    def forward_batch(X_batch):
        # X_batch: (b, d)
        patches = np.lib.stride_tricks.sliding_window_view(X_batch, KERNEL_SIZE, axis=1)  # (b, out_len, KERNEL_SIZE)
        conv_out = np.einsum('bok,fk->bof', patches, conv_w) + conv_b  # (b, out_len, NUM_FILTERS)
        relu_out = np.maximum(conv_out, 0)
        pooled = relu_out.max(axis=1)  # (b, NUM_FILTERS)
        logits = pooled @ dense_w + dense_b  # (b, C)
        return logits, pooled, relu_out, patches

    def loss_grad(logits, y_batch):
        b = logits.shape[0]
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        return probs / b

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X_norm[idx]
            y_batch = y[idx]
            logits, pooled, relu_out, patches = forward_batch(X_batch)
            g_logits = loss_grad(logits, y_batch)

            # Dense gradients
            g_dense_w = pooled.T @ g_logits + L2 * dense_w
            g_dense_b = g_logits.sum(axis=0)
            g_pooled = g_logits @ dense_w.T  # (b, NUM_FILTERS)

            # Max‑pool backprop
            g_relu = np.zeros_like(relu_out)
            max_idx = relu_out.argmax(axis=1)  # (b, NUM_FILTERS)
            for i in range(len(y_batch)):
                for f in range(NUM_FILTERS):
                    g_relu[i, max_idx[i, f], f] = g_pooled[i, f]

            # ReLU derivative
            g_conv = g_relu * (relu_out > 0)

            # Conv gradients
            g_conv_w = np.einsum('bok,bof->fk', patches, g_conv) + L2 * conv_w
            g_conv_b = g_conv.sum(axis=(0, 1))

            grads = [g_conv_w, g_conv_b, g_dense_w, g_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights: magic, d, NUM_FILTERS, KERNEL_SIZE, C; then mean, std, conv_w, conv_b, dense_w, dense_b (all float32)
    header = struct.pack("<5i", 0x434F4E56, d, NUM_FILTERS, KERNEL_SIZE, C)
    out = header
    out += mean.astype(np.float32).tobytes()
    out += std.astype(np.float32).tobytes()
    out += conv_w.astype(np.float32).tobytes()
    out += conv_b.astype(np.float32).tobytes()
    out += dense_w.astype(np.float32).tobytes()
    out += dense_b.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Each input record = 64 bytes. Output = 1 byte (class 0/1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || num_filters != 8 || kernel_size != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int out_len = d - kernel_size + 1;  // 60
    long expected = 20 + (long)(d + d + num_filters * kernel_size + num_filters + num_filters * C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + num_filters * kernel_size;
    const float *dense_w = conv_b + num_filters;
    const float *dense_b = dense_w + num_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *patches = malloc(sizeof(float) * out_len * kernel_size);
    float *pooled = malloc(sizeof(float) * num_filters);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build normalized patches
        for (int p = 0; p < out_len; p++) {
            for (int kk = 0; kk < kernel_size; kk++) {
                int idx = p + kk;
                float val = (xi[idx] - mean[idx]) / std[idx];
                patches[p * kernel_size + kk] = val;
            }
        }

        // Convolution + ReLU + max pooling
        for (int f = 0; f < num_filters; f++) {
            float max_val = -1e30f;
            for (int p = 0; p < out_len; p++) {
                float sum = conv_b[f];
                const float *w = conv_w + f * kernel_size;
                const float *pat = patches + p * kernel_size;
                for (int kk = 0; kk < kernel_size; kk++) sum += pat[kk] * w[kk];
                float relu = sum > 0.0f ? sum : 0.0f;
                if (relu > max_val) max_val = relu;
            }
            pooled[f] = max_val;
        }

        // Dense layer
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < num_filters; f++) sum += pooled[f] * dense_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(patches); free(pooled); free(logits);
    return 0;
}
```