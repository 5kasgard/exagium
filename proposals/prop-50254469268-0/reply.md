```hypothesis
Family: label-cnn1d (1D CNN with global average pooling). The anomaly windows are 64-sample quantized sinusoids where 10% contain a localized spike, level shift, or frequency change. A small 1D convolution (8 filters, kernel 5) with shared weights can detect these local temporal patterns regardless of position, while per-position z-score normalization handles the sinusoid's phase-dependent amplitude distribution. Global average pooling yields a fixed-size representation for a final linear classifier. This should beat the position-wise linear model (label-linear) on accuracy because it learns translation-invariant anomaly detectors, while keeping inference extremely cheap (~2k FLOPs/item). If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: per-position z-score norm -> Conv1d(1->8, kernel=5, padding=2) -> ReLU
-> GlobalAvgPool -> Linear(8->2). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  int32 magic=0x434E4E31, d=64, kernel=5, filters=8, classes=2
  float32 mean[64], std[64]
  float32 conv_w[8][5], conv_b[8]
  float32 linear_w[8][2], linear_b[2]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
KERNEL = 5
FILTERS = 8
PADDING = 2  # (KERNEL-1)//2 for same length
EPS = 1e-8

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
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Per-position z-score normalization
    mean = X_bytes.mean(axis=0).astype(np.float64)
    std = X_bytes.std(axis=0).astype(np.float64)
    std[std < EPS] = 1.0
    X = (X_bytes.astype(np.float64) - mean) / std  # (n, 64)

    # Initialize weights
    # conv_w: (FILTERS, KERNEL)
    scale = math.sqrt(6.0 / (1 * KERNEL))
    conv_w = rng.uniform(-scale, scale, (FILTERS, KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, dtype=np.float32)
    # linear_w: (FILTERS, C)
    scale2 = math.sqrt(6.0 / FILTERS)
    linear_w = rng.uniform(-scale2, scale2, (FILTERS, C)).astype(np.float32)
    linear_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    param_shapes = [p.shape for p in params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute sliding windows for convolution (im2col)
    # For each sample, we want (64, KERNEL) with zero padding
    # We'll do it per batch in the loop for memory efficiency.

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx].astype(np.float32)  # (b, 64)
            yy = y[idx]
            b = x.shape[0]

            # --- Forward ---
            # Pad x: (b, 64) -> (b, 64 + 2*PADDING)
            x_pad = np.pad(x, ((0,0), (PADDING, PADDING)), mode='constant')  # (b, 74)
            # im2col: (b, 64, KERNEL)
            cols = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL, axis=1)  # (b, 64, 5)
            # Conv: (b, 64, FILTERS) = sum_k cols[b, :, k] * conv_w[f, k]
            conv_out = np.einsum('bpk,fk->bpf', cols, conv_w) + conv_b  # (b, 64, FILTERS)
            relu_out = np.maximum(conv_out, 0.0)
            # Global average pool over positions
            pool_out = relu_out.mean(axis=1)  # (b, FILTERS)
            logits = pool_out @ linear_w + linear_b  # (b, C)

            # Softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            grad_logits = probs.copy()
            grad_logits[np.arange(b), yy] -= 1.0
            grad_logits /= b

            # --- Backward ---
            # linear_w, linear_b
            grad_linear_w = pool_out.T @ grad_logits  # (FILTERS, C)
            grad_linear_b = grad_logits.sum(axis=0)   # (C,)
            # pool_out
            grad_pool = grad_logits @ linear_w.T  # (b, FILTERS)
            # relu_out
            grad_relu = grad_pool[:, None, :] / 64.0  # (b, 1, FILTERS) broadcast to (b, 64, FILTERS)
            grad_relu = grad_relu * (conv_out > 0).astype(np.float32)  # (b, 64, FILTERS)
            # conv_out -> conv_w, conv_b
            grad_conv_b = grad_relu.sum(axis=(0,1))  # (FILTERS,)
            # grad_conv_w: sum over batch and positions of cols * grad_relu
            # cols: (b, 64, KERNEL), grad_relu: (b, 64, FILTERS)
            grad_conv_w = np.einsum('bpk,bpf->fk', cols, grad_relu)  # (FILTERS, KERNEL)

            # L2 regularization
            grad_conv_w += L2 * conv_w
            grad_linear_w += L2 * linear_w

            grads = [grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, KERNEL, FILTERS, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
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
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=64, kernel=5, filters=8, classes=2
 *   float32 mean[64], std[64]
 *   float32 conv_w[8][5], conv_b[8]
 *   float32 linear_w[8][2], linear_b[2]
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], kernel = hd[2], filters = hd[3], classes = hd[4];
    if (d != 64 || kernel != 5 || filters != 8 || classes != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 20 + (long)d * 4 * 2 + (long)filters * kernel * 4 + (long)filters * 4
                    + (long)filters * classes * 4 + (long)classes * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)filters * kernel;
    const float *linear_w = conv_b + filters;
    const float *linear_b = linear_w + (long)filters * classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float *padded = (float *)malloc((d + 2 * 2) * sizeof(float)); // 64 + 4 = 68
    float *conv_out = (float *)malloc(d * filters * sizeof(float));
    float *pool_out = (float *)malloc(filters * sizeof(float));
    float *logits = (float *)malloc(classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and pad
        for (int p = 0; p < 2; p++) padded[p] = 0.0f; // left padding
        for (int p = 0; p < d; p++) {
            float val = (xi[p] - mean[p]) / std[p];
            padded[2 + p] = val;
        }
        for (int p = 0; p < 2; p++) padded[2 + d + p] = 0.0f; // right padding

        // Convolution + ReLU
        for (int f = 0; f < filters; f++) {
            const float *w = conv_w + f * kernel;
            float b = conv_b[f];
            for (int p = 0; p < d; p++) {
                float sum = b;
                for (int kk = 0; kk < kernel; kk++) {
                    sum += padded[p + kk] * w[kk];
                }
                conv_out[p * filters + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < filters; f++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += conv_out[p * filters + f];
            pool_out[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < classes; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < filters; f++) {
                sum += pool_out[f] * linear_w[f * classes + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(padded); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    free(wbuf);
    return 0;
}
```