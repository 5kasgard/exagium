```hypothesis
Family: label-cnn1d (1D convolutional network with global average pooling).
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns in the 64-sample windows. A small 1D CNN learns translation-invariant detectors for these patterns, while a linear model only sees per-sample statistics. With 8 filters of kernel size 5, the model has ~66 parameters, so inference cost is very low (a few hundred FLOPs per window).
Failure: If dev accuracy does not exceed label-linear by at least 0.5% absolute, the added complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64) -> inverse quantization -> Conv1D(8 filters, kernel=5, same pad, ReLU)
-> GlobalAvgPool -> Dense(2) -> softmax. Trained with Adam, deterministic seed.
Weights format: magic 0x434E4E31, int32: version, input_len, num_filters, kernel_size, num_classes;
float32: conv_w[num_filters][kernel_size], conv_b[num_filters], dense_w[num_filters][num_classes], dense_b[num_classes]."""
import json, math, struct, sys

import numpy as np

SEED = 2027
LR = 1e-3
L2 = 1e-5
BATCH = 32
EPOCHS = 80
NUM_FILTERS = 8
KERNEL_SIZE = 5
NUM_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def quantize_inv(x):
    # x is uint8 0..255, return float32 approx original signal in [-4,4]
    return (x.astype(np.float32) / 255.0) * 8.0 - 4.0


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # inverse quantization (same for all positions)
    X = quantize_inv(X_bytes)  # (n, 64)
    X = X[:, :, None]  # (n, 64, 1)

    rng = np.random.default_rng(SEED)

    # Initialize weights
    # conv_w: (num_filters, kernel_size)
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    # dense_w: (num_filters, num_classes)
    dense_w = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), size=(NUM_FILTERS, NUM_CLASSES)).astype(np.float32)
    dense_b = np.zeros(NUM_CLASSES, dtype=np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute indices for same padding: output length = 64
    # For each output position i (0..63), kernel indices: i - 2 .. i + 2 (kernel_size=5)
    # We'll implement convolution via im2col for simplicity (small sizes)
    def im2col(x):
        # x: (batch, 64, 1) -> (batch, 64, kernel_size)
        batch = x.shape[0]
        col = np.zeros((batch, 64, KERNEL_SIZE), dtype=np.float32)
        pad = KERNEL_SIZE // 2
        x_pad = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
        for i in range(64):
            col[:, i, :] = x_pad[:, i:i+KERNEL_SIZE, 0]
        return col  # (batch, 64, 5)

    def forward(x_col):
        # x_col: (batch, 64, 5)
        # conv: (batch, 64, num_filters)
        conv_out = np.einsum('bij,fj->bif', x_col, conv_w) + conv_b  # (batch, 64, num_filters)
        relu_out = np.maximum(conv_out, 0)
        # global average pool over time (axis=1)
        pooled = relu_out.mean(axis=1)  # (batch, num_filters)
        logits = pooled @ dense_w + dense_b  # (batch, num_classes)
        return conv_out, relu_out, pooled, logits

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad, probs

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            x_col = im2col(x_batch)
            conv_out, relu_out, pooled, logits = forward(x_col)
            loss, grad_logits, _ = softmax_cross_entropy(logits, y_batch)
            epoch_loss += loss * len(idx)

            # Backprop
            # grad_logits: (batch, num_classes)
            # dense_w: (num_filters, num_classes)
            grad_dense_w = pooled.T @ grad_logits + L2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ dense_w.T  # (batch, num_filters)

            # through global avg pool: grad_relu = grad_pooled[:, None, :] / 64
            grad_relu = grad_pooled[:, None, :] / 64.0  # (batch, 1, num_filters) -> broadcast to (batch, 64, num_filters)
            # through ReLU
            grad_conv = grad_relu * (conv_out > 0)  # (batch, 64, num_filters)
            # through conv: grad_conv_w = sum over batch and time of x_col * grad_conv
            # x_col: (batch, 64, 5), grad_conv: (batch, 64, num_filters)
            grad_conv_w = np.einsum('bij,bif->fj', x_col, grad_conv) + L2 * conv_w
            grad_conv_b = grad_conv.sum(axis=(0,1))

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

            conv_w, conv_b, dense_w, dense_b = params

        if epoch % 10 == 0:
            print(f"epoch {epoch} loss {epoch_loss/n:.4f}", file=sys.stderr)

    # Save weights
    magic = 0x434E4E31  # "CNN1"
    version = 1
    input_len = 64
    kernel_size = KERNEL_SIZE
    num_filters = NUM_FILTERS
    num_classes = NUM_CLASSES

    # Validate shapes
    assert conv_w.shape == (num_filters, kernel_size)
    assert conv_b.shape == (num_filters,)
    assert dense_w.shape == (num_filters, num_classes)
    assert dense_b.shape == (num_classes,)

    out = struct.pack("<iiiiii", magic, version, input_len, num_filters, kernel_size, num_classes)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0 or 1).
 * Weights format: magic 0x434E4E31, int32 version, input_len, num_filters, kernel_size, num_classes;
 * float32 conv_w[num_filters][kernel_size], conv_b[num_filters], dense_w[num_filters][num_classes], dense_b[num_classes]. */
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
    if (nw < 24) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int version = hd[1];
    int input_len = hd[2];
    int num_filters = hd[3];
    int kernel_size = hd[4];
    int num_classes = hd[5];
    if (version != 1 || input_len != 64 || kernel_size != 5 || num_classes != 2 || num_filters != 8) {
        fprintf(stderr, "bad weights: unexpected dimensions\n"); return 3;
    }
    size_t expected = 24
        + (size_t)num_filters * kernel_size * sizeof(float)
        + (size_t)num_filters * sizeof(float)
        + (size_t)num_filters * num_classes * sizeof(float)
        + (size_t)num_classes * sizeof(float);
    if (nw != (long)expected) {
        fprintf(stderr, "bad weights: size mismatch %ld vs %zu\n", nw, expected); return 3;
    }

    const float *ptr = (const float *)(hd + 6);
    const float *conv_w = ptr; ptr += num_filters * kernel_size;
    const float *conv_b = ptr; ptr += num_filters;
    const float *dense_w = ptr; ptr += num_filters * num_classes;
    const float *dense_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Allocate intermediate buffers
    float *input_f = malloc(input_len * sizeof(float));
    float *conv_out = malloc(input_len * num_filters * sizeof(float));
    float *pooled = malloc(num_filters * sizeof(float));
    float *logits = malloc(num_classes * sizeof(float));

    int pad = kernel_size / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != input_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, input_len); return 3; }

        // Inverse quantization: (byte/255)*8 - 4
        for (int j = 0; j < input_len; j++) {
            input_f[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        // Convolution with same padding
        for (int f = 0; f < num_filters; f++) {
            const float *w = conv_w + f * kernel_size;
            float b = conv_b[f];
            for (int t = 0; t < input_len; t++) {
                float sum = b;
                for (int kk = 0; kk < kernel_size; kk++) {
                    int idx = t - pad + kk;
                    float val = (idx >= 0 && idx < input_len) ? input_f[idx] : 0.0f;
                    sum += val * w[kk];
                }
                conv_out[t * num_filters + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < num_filters; f++) {
            float sum = 0.0f;
            for (int t = 0; t < input_len; t++) {
                sum += conv_out[t * num_filters + f];
            }
            pooled[f] = sum / input_len;
        }

        // Dense layer
        for (int c = 0; c < num_classes; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pooled[f] * dense_w[f * num_classes + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(input_f);
    free(conv_out);
    free(pooled);
    free(logits);
    free(wbuf);
    if (x) free(x);
    return 0;
}
```