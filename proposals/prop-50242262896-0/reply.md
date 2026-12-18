```hypothesis
Family: label-cnn1d (1D convolutional net with global average pooling).
Why: The anomaly types (spike, level shift, frequency change) create local temporal patterns that a small 1D CNN can capture better than a per-position linear model. With 4 filters of kernel 5, global average pooling, and a 2-class dense head, the model has ~162 parameters, keeping inference fast (O(d*k*filters)) while adding translation-invariant feature extraction.
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5% (absolute), the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for fixed-length byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position normalization -> Conv1D(4 filters, kernel=5, padding='same', ReLU)
-> GlobalAveragePooling1D -> Dense(2) -> softmax.
Exported weights: magic 0x434E4E31, d, num_filters, kernel_size, C;
float32 mean[d], std[d], conv_w[num_filters][kernel_size], conv_b[num_filters],
dense_w[num_filters][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 4
KERNEL_SIZE = 5  # odd, so padding same keeps length
C = 2  # classes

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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std  # (n, d)

    # initialize weights
    # conv: (num_filters, kernel_size)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (KERNEL_SIZE * 1)), (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # dense: (NUM_FILTERS, C)
    dense_w = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # padding for same convolution
    pad = KERNEL_SIZE // 2

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]  # (b, d)
            yy = y[idx]
            b = x.shape[0]

            # forward conv: (b, d, num_filters)
            # manual convolution for small kernel
            conv_out = np.zeros((b, d, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    pos = k - pad
                    if pos < 0:
                        src = x[:, :d + pos]
                        dst = conv_out[:, -pos:, f]
                    elif pos > 0:
                        src = x[:, pos:]
                        dst = conv_out[:, :d - pos, f]
                    else:
                        src = x
                        dst = conv_out[:, :, f]
                    dst += src * conv_w[f, k]
                conv_out[:, :, f] += conv_b[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0)

            # global average pooling over time
            gap = relu_out.mean(axis=1)  # (b, num_filters)

            # dense
            logits = gap @ dense_w + dense_b  # (b, C)

            # softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # backward dense
            grad_dense_w = gap.T @ grad_logits + L2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ dense_w.T  # (b, num_filters)

            # backward global average pooling: divide by d
            grad_relu = grad_gap[:, None, :] / d  # (b, 1, num_filters) broadcast to (b, d, num_filters)

            # backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                grad_conv_b[f] = grad_conv[:, :, f].sum()
                for k in range(KERNEL_SIZE):
                    pos = k - pad
                    if pos < 0:
                        src = x[:, :d + pos]
                        g = grad_conv[:, -pos:, f]
                    elif pos > 0:
                        src = x[:, pos:]
                        g = grad_conv[:, :d - pos, f]
                    else:
                        src = x
                        g = grad_conv[:, :, f]
                    grad_conv_w[f, k] = (src * g).sum() + L2 * conv_w[f, k]

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # header: magic, d, num_filters, kernel_size, C
    header = struct.pack("<5i", 0x434E4E31, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        dense_w.astype("<f4").tobytes() +
        dense_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 4 || K != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }

    // expected floats: mean[d], std[d], conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C]
    long expected_floats = 2L * d + (long)F * K + F + (long)F * C + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *gap = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding same, ReLU
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int src_idx = j + kk - pad;
                    if (src_idx >= 0 && src_idx < d) {
                        sum += norm[src_idx] * w[kk];
                    }
                }
                conv_out[f * d + j] = sum > 0 ? sum : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[f * d + j];
            gap[f] = sum / d;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) {
                sum += gap[f] * dense_w[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```