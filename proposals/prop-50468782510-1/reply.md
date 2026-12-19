```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear). 
Why: Anomalies are local temporal patterns (spike, level shift, frequency change). A small Conv1D with kernel size 3 can detect these local deviations better than a linear model on raw bytes, while global max pooling aggregates the strongest response across the window. The model has only ~600 parameters, so inference cost remains low (a few hundred multiply-adds per item). 
Failure signal: If dev accuracy does not exceed label-linear by at least 0.5% (absolute) or if instructions per item exceed 2× label-linear, the family does not justify its complexity.
```

```python
"""label-conv1d: 1D convolution (8 filters, kernel 3) + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  magic(0x434F4E56), d, n_filters, kernel_size, C,
  mean[d], std[d], conv_w[n_filters][kernel_size], conv_b[n_filters],
  lin_w[n_filters][C], lin_b[C]  (all float32)"""
import json, math, struct, sys

import numpy as np

N_FILTERS = 8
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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Global per-byte z-score normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)  # (n, d)

    # Initialize parameters
    # conv_w: (n_filters, kernel_size)
    conv_w = rng.normal(0, math.sqrt(2.0 / (KERNEL_SIZE)), (N_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    # lin_w: (n_filters, C)
    lin_w = rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]           # (b, d)
            yy = y[idx]               # (b,)

            # Forward
            # Conv1D with padding=1 (output length d)
            b = x.shape[0]
            # Pad: (b, d+2) with zeros on both sides
            x_pad = np.pad(x, ((0,0), (1,1)), mode='constant')
            # Compute convolution: for each filter, slide kernel
            conv_out = np.zeros((b, N_FILTERS, d), np.float32)
            for f in range(N_FILTERS):
                w = conv_w[f]  # (3,)
                # Vectorized over batch and positions
                conv_out[:, f, :] = (x_pad[:, :d] * w[0] +
                                     x_pad[:, 1:d+1] * w[1] +
                                     x_pad[:, 2:d+2] * w[2]) + conv_b[f]
            # ReLU
            conv_out = np.maximum(conv_out, 0)
            # Global max pooling over time
            pooled = conv_out.max(axis=2)  # (b, n_filters)
            # Linear
            logits = pooled @ lin_w + lin_b  # (b, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # Backprop linear
            grad_lin_w = pooled.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ lin_w.T  # (b, n_filters)

            # Backprop max pooling: gradient only at max positions
            # For each filter, find max positions per batch
            max_pos = conv_out.argmax(axis=2)  # (b, n_filters)
            grad_conv_out = np.zeros_like(conv_out)
            for i in range(b):
                for f in range(N_FILTERS):
                    grad_conv_out[i, f, max_pos[i, f]] = grad_pooled[i, f]

            # Backprop ReLU
            grad_conv_out[conv_out == 0] = 0

            # Backprop conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(N_FILTERS):
                g = grad_conv_out[:, f, :]  # (b, d)
                # gradient w.r.t weights: sum over batch and positions of input * grad
                # input patches: x_pad[:, i:i+3] for each position i
                grad_conv_w[f, 0] = (x_pad[:, :d] * g).sum()
                grad_conv_w[f, 1] = (x_pad[:, 1:d+1] * g).sum()
                grad_conv_w[f, 2] = (x_pad[:, 2:d+2] * g).sum()
                grad_conv_w[f] += L2 * conv_w[f]
                grad_conv_b[f] = g.sum()

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434F4E56  # "CONV"
    out = struct.pack("<5i", magic, d, N_FILTERS, KERNEL_SIZE, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], n_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || n_filters != 8 || kernel_size != 3 || C != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    size_t expected = 20 +
        (size_t)d * 4 +           // mean
        (size_t)d * 4 +           // std
        (size_t)n_filters * kernel_size * 4 +  // conv_w
        (size_t)n_filters * 4 +   // conv_b
        (size_t)n_filters * C * 4 + // lin_w
        (size_t)C * 4;            // lin_b
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (size_t)n_filters * kernel_size;
    const float *lin_w = conv_b + n_filters;
    const float *lin_b = lin_w + (size_t)n_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc((size_t)n_filters * d * sizeof(float));
    float *pooled = malloc(n_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D with padding=1
        for (int f = 0; f < n_filters; f++) {
            const float *w = conv_w + f * kernel_size;
            float b = conv_b[f];
            float max_val = -1e30f;
            for (int j = 0; j < d; j++) {
                float sum = b;
                // kernel indices: j-1, j, j+1
                if (j > 0) sum += x_norm[j-1] * w[0];
                sum += x_norm[j] * w[1];
                if (j+1 < d) sum += x_norm[j+1] * w[2];
                // ReLU
                if (sum < 0) sum = 0;
                conv_out[f * d + j] = sum;
                if (sum > max_val) max_val = sum;
            }
            pooled[f] = max_val;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < n_filters; f++) {
                sum += pooled[f] * lin_w[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wb); free(x); free(x_norm); free(conv_out); free(pooled); free(logits);
    return 0;
}
```