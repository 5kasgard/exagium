```hypothesis
The label-conv1d family uses a tiny 1D convolution (8 filters, kernel 3) with global max-pooling to detect local anomaly patterns (spikes, level shifts, frequency changes) that a linear model misses. It should beat label-linear on dev accuracy by >0.5% while adding only ~1500 multiply-adds per item. If dev accuracy does not exceed label-linear by at least 0.5%, the extra complexity is not justified.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters tuned on the last 20% of train.in (validation split)
SEED = 1
LR = 1e-3
EPOCHS = 50
BATCH = 64
NUM_FILTERS = 8
KERNEL_SIZE = 3
L2 = 1e-4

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
    d = X.shape[1]          # 64
    C = card["classes"]     # 2
    rng = np.random.default_rng(SEED)

    # Per-position normalization (ordinal features)
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (Xf - mean) / std

    # Model parameters
    W_conv = rng.normal(0, np.sqrt(2.0 / KERNEL_SIZE), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)
    W_lin  = rng.normal(0, np.sqrt(2.0 / NUM_FILTERS), size=(NUM_FILTERS, C)).astype(np.float32)
    b_lin  = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    n = X_norm.shape[0]
    pad = KERNEL_SIZE // 2
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_norm[idx]
            yb = y[idx]
            bs = len(idx)

            # Forward: convolution with same padding
            x_pad = np.pad(xb, ((0,0), (pad, pad)), mode='constant')
            conv_out = np.zeros((bs, d, NUM_FILTERS), dtype=np.float32)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    conv_out[:, :, f] += x_pad[:, k:k+d] * W_conv[f, k]
                conv_out[:, :, f] += b_conv[f]
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)                 # (bs, NUM_FILTERS)
            logits = pool_out @ W_lin + b_lin               # (bs, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = probs / bs

            # Backward linear
            grad_W_lin = pool_out.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T               # (bs, NUM_FILTERS)

            # Backward max-pooling (only max position gets gradient)
            grad_relu = np.zeros_like(relu_out)
            for b in range(bs):
                for f in range(NUM_FILTERS):
                    max_pos = np.argmax(relu_out[b, :, f])
                    grad_relu[b, max_pos, f] = grad_pool[b, f]

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward convolution
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_W_conv[f, k] = np.sum(grad_conv[:, :, f] * x_pad[:, k:k+d])
                grad_b_conv[f] = np.sum(grad_conv[:, :, f])
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights: magic, d, num_filters, kernel_size, C, mean, std, W_conv, b_conv, W_lin, b_lin
    magic = 0x434E5631  # 'CNV1'
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    unsigned char *weights_data = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)weights_data;
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || C != 2 || num_filters != 8 || kernel_size != 3) { fprintf(stderr, "unexpected architecture\n"); return 3; }

    long expected = 20
        + (long)d * 4 * 2
        + (long)num_filters * kernel_size * 4
        + (long)num_filters * 4
        + (long)num_filters * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *W_conv = ptr; ptr += num_filters * kernel_size;
    float *b_conv = ptr; ptr += num_filters;
    float *W_lin  = ptr; ptr += num_filters * C;
    float *b_lin  = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int pad = kernel_size / 2;
    int padded_d = d + 2 * pad;
    float *x_norm = malloc(d * sizeof(float));
    float *x_pad  = malloc(padded_d * sizeof(float));
    float *pool_out = malloc(num_filters * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        memset(x_pad, 0, padded_d * sizeof(float));
        memcpy(x_pad + pad, x_norm, d * sizeof(float));

        for (int f = 0; f < num_filters; f++) {
            float max_val = -1e30f;
            for (int j = 0; j < d; j++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += x_pad[j + kk] * W_conv[f * kernel_size + kk];
                }
                if (sum < 0) sum = 0;
                if (sum > max_val) max_val = sum;
            }
            pool_out[f] = max_val;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < num_filters; f++) {
                sum += pool_out[f] * W_lin[f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(x_norm);
    free(x_pad);
    free(pool_out);
    free(logits);
    if (x) free(x);
    free(weights_data);
    return 0;
}
```