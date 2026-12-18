```hypothesis
Family: label-cnn1d (1D convolutional network with global max pooling).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D CNN can detect better than a linear model. With 8 filters of kernel size 3, ReLU, and global max pooling, the model captures shift-invariant features while staying extremely lightweight.
Failure: If dev accuracy does not exceed label-linear, or if inference instructions per item exceed label-linear by more than 2×.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-scoring -> Conv1D(8 filters, kernel=3, ReLU) -> GlobalMaxPool -> Dense(2).
Adam lr=1e-3, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
NUM_FILTERS = 8
KERNEL_SIZE = 3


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
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std  # (n, d)
    X_norm = X_norm[:, :, None]  # (n, d, 1)

    # Initialize weights
    fan_in_conv = KERNEL_SIZE * 1
    W_conv = rng.normal(0, math.sqrt(2.0 / fan_in_conv), size=(NUM_FILTERS, KERNEL_SIZE, 1)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)
    W_dense = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), size=(NUM_FILTERS, 2)).astype(np.float32)
    b_dense = np.zeros(2, dtype=np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    out_len = d - KERNEL_SIZE + 1  # 62

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]
            yy = y[idx]
            B = x.shape[0]

            # Forward conv
            conv_out = np.zeros((B, out_len, NUM_FILTERS), dtype=np.float32)
            for f in range(NUM_FILTERS):
                for i in range(out_len):
                    conv_out[:, i, f] = np.sum(x[:, i:i + KERNEL_SIZE, 0] * W_conv[f, :, 0], axis=1)
            conv_out += b_conv
            relu_out = np.maximum(conv_out, 0)

            # Global max pooling
            pooled = np.max(relu_out, axis=1)  # (B, F)

            # Dense
            logits = pooled @ W_dense + b_dense  # (B, 2)

            # Loss gradient
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            # Backprop dense
            grad_W_dense = pooled.T @ grad_logits
            grad_b_dense = np.sum(grad_logits, axis=0)
            grad_pooled = grad_logits @ W_dense.T  # (B, F)

            # Backprop max pooling
            grad_relu_out = np.zeros_like(relu_out)
            max_indices = np.argmax(relu_out, axis=1)  # (B, F)
            for b in range(B):
                for f in range(NUM_FILTERS):
                    grad_relu_out[b, max_indices[b, f], f] = grad_pooled[b, f]

            # Backprop ReLU
            grad_conv_out = grad_relu_out * (conv_out > 0)

            # Backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                grad_b_conv[f] = np.sum(grad_conv_out[:, :, f])
                for k in range(KERNEL_SIZE):
                    grad_W_conv[f, k, 0] = np.sum(x[:, k:k + out_len, 0] * grad_conv_out[:, :, f])

            # Adam update
            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, 2)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Weights format: magic 0x434E4E31, int32 d, num_filters, kernel_size, num_classes;
 * float32 mean[d], std[d], W_conv[num_filters*kernel_size], b_conv[num_filters],
 * W_dense[num_filters*num_classes], b_dense[num_classes]. */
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
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3], num_classes = hd[4];
    if (num_classes != 2 || d != 64 || kernel_size != 3 || num_filters != 8) {
        fprintf(stderr, "unexpected architecture\n"); return 3; }
    int out_len = d - kernel_size + 1;  // 62
    long expected = 20 + (long)d * 2 * 4 + (long)num_filters * kernel_size * 4
                    + (long)num_filters * 4 + (long)num_filters * num_classes * 4 + (long)num_classes * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)num_filters * kernel_size;
    const float *W_dense = b_conv + num_filters;
    const float *b_dense = W_dense + (long)num_filters * num_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * out_len * num_filters);
    float *pooled = malloc(sizeof(float) * num_filters);
    float *logits = malloc(sizeof(float) * num_classes);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // Convolution + ReLU
        for (int f = 0; f < num_filters; f++) {
            const float *wf = W_conv + f * kernel_size;
            for (int p = 0; p < out_len; p++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < kernel_size; kk++) sum += norm[p + kk] * wf[kk];
                conv_out[p * num_filters + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < num_filters; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < out_len; p++) {
                float v = conv_out[p * num_filters + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Dense
        for (int c = 0; c < num_classes; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < num_filters; f++) sum += pooled[f] * W_dense[f * num_classes + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(norm); free(conv_out); free(pooled); free(logits);
    return 0;
}
```