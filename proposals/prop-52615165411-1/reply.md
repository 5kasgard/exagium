```hypothesis
Family: label-conv1d. A tiny 1D convolution (8 filters, kernel 5) with global max-pooling and a linear head captures the local temporal signatures of spikes, level shifts, and frequency changes better than per-position linear models. The model has ~200 parameters, trains in seconds, and adds only a few hundred integer ops per inference. If dev accuracy does not exceed label-linear, or if cycles/item exceed label-linear by >20%, the hypothesis fails.
```
```python
"""label-conv1d: 1D conv (8 filters, kernel 5) + global max pool + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  magic uint32 = 0x434E5631  ("CVN1")
  int32 d=64, kernel=5, filters=8, classes=2
  float32 mean[64], std[64]
  float32 conv_w[8][5], conv_b[8]
  float32 lin_w[8][2], lin_b[2]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
FILTERS = 8
KERNEL = 5
PADDING = 2  # (KERNEL-1)//2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]  # 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # He init for conv (ReLU), Xavier for linear
    fan_in_conv = KERNEL
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in_conv), (FILTERS, KERNEL))).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    fan_in_lin = FILTERS
    lin_w = (rng.normal(0, math.sqrt(2.0 / fan_in_lin), (FILTERS, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Pre-padded input for convolution (we'll pad per batch)
    pad_width = ((0, 0), (PADDING, PADDING))

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]  # (b, d)
            yy = y[idx]
            b = x.shape[0]

            # Pad
            xp = np.pad(x, pad_width, mode='constant')  # (b, d+4)

            # Forward conv
            conv_out = np.zeros((b, FILTERS, d), np.float32)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    conv_out[:, f, :] += xp[:, k:k+d] * conv_w[f, k]
                conv_out[:, f, :] += conv_b[f]
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global max pool
            pool_out = relu_out.max(axis=2)  # (b, FILTERS)
            # Linear
            logits = pool_out @ lin_w + lin_b  # (b, C)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            grad_logits = probs.copy()
            grad_logits[np.arange(b), yy] -= 1.0
            grad_logits /= b

            # Backprop linear
            grad_lin_w = pool_out.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T  # (b, FILTERS)

            # Backprop max pool: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            # For each sample and filter, find argmax over time
            # Since d=64 is small, we can loop
            for i in range(b):
                for f in range(FILTERS):
                    t_max = np.argmax(relu_out[i, f])
                    grad_relu[i, f, t_max] = grad_pool[i, f]

            # Backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    grad_conv_w[f, k] = (grad_conv[:, f, :] * xp[:, k:k+d]).sum() + L2 * conv_w[f, k]
                grad_conv_b[f] = grad_conv[:, f, :].sum()

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    magic = 0x434E5631
    header = struct.pack("<5i", magic, d, KERNEL, FILTERS, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E5631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], kernel = hd[2], filters = hd[3], classes = hd[4];
    if (d != 64 || kernel != 5 || filters != 8 || classes != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    int padding = (kernel - 1) / 2;  // 2
    int pd = d + 2 * padding;  // 68
    size_t expected = 20 + (size_t)(d + d + filters * kernel + filters + filters * classes + classes) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (size_t)filters * kernel;
    const float *lin_w = conv_b + filters;
    const float *lin_b = lin_w + (size_t)filters * classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xp = malloc(pd * sizeof(float));
    float *conv_out = malloc(filters * d * sizeof(float));
    float *pool_out = malloc(filters * sizeof(float));
    float *logits = malloc(classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and pad
        for (int j = 0; j < d; j++) {
            xp[padding + j] = (xi[j] - mean[j]) / std[j];
        }
        for (int j = 0; j < padding; j++) {
            xp[j] = 0.0f;
            xp[padding + d + j] = 0.0f;
        }

        // Convolution + ReLU
        for (int f = 0; f < filters; f++) {
            const float *w = conv_w + f * kernel;
            float b = conv_b[f];
            float *out_f = conv_out + f * d;
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < kernel; kk++) {
                    sum += xp[t + kk] * w[kk];
                }
                out_f[t] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < filters; f++) {
            const float *src = conv_out + f * d;
            float mx = src[0];
            for (int t = 1; t < d; t++) if (src[t] > mx) mx = src[t];
            pool_out[f] = mx;
        }

        // Linear
        for (int c = 0; c < classes; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < filters; f++) {
                sum += pool_out[f] * lin_w[f * classes + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }

    free(xp); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    free(wb);
    return 0;
}
```