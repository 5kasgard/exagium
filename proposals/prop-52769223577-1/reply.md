```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 5, ReLU, global max+avg pooling, linear head) on per-position z-scored bytes. Anomalies are temporal: spikes (local max), level shifts (global mean), frequency changes (spectral); conv+pooling captures these better than per-position linear. Failure: dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```
```python
import json, math, struct, sys

import numpy as np

NUM_FILTERS = 8
KERNEL_SIZE = 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Z = (Xf - mean) / std

    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    linear_w = rng.normal(0, math.sqrt(2.0 / (2 * NUM_FILTERS)), (2 * NUM_FILTERS, C)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    pad = KERNEL_SIZE // 2
    Z_pad = np.pad(Z, ((0, 0), (pad, pad)), mode='constant')
    Z_col = np.lib.stride_tricks.sliding_window_view(Z_pad, KERNEL_SIZE, axis=1)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z_col[idx]
            yy = y[idx]
            b = len(idx)

            conv_out = z @ conv_w.T + conv_b
            relu_out = np.maximum(conv_out, 0)
            max_pool = relu_out.max(axis=1)
            avg_pool = relu_out.mean(axis=1)
            feat = np.concatenate([max_pool, avg_pool], axis=1)
            logits = feat @ linear_w + linear_b

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(b), yy] -= 1.0
            grad_logits /= b

            grad_linear_w = feat.T @ grad_logits
            grad_linear_b = grad_logits.sum(axis=0)
            grad_feat = grad_logits @ linear_w.T

            grad_max = grad_feat[:, :NUM_FILTERS]
            grad_avg = grad_feat[:, NUM_FILTERS:]

            grad_relu = np.zeros_like(relu_out)
            max_idx = relu_out.argmax(axis=1)
            for i in range(b):
                for f in range(NUM_FILTERS):
                    grad_relu[i, max_idx[i, f], f] += grad_max[i, f]
            grad_relu += grad_avg[:, None, :] / d

            grad_conv = grad_relu * (conv_out > 0)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                grad_conv_w[f] = (grad_conv[:, :, f].T @ z).sum(axis=0)
                grad_conv_b[f] = grad_conv[:, :, f].sum()

            grad_conv_w += L2 * conv_w
            grad_linear_w += L2 * linear_w

            grads = [grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434F4E56
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_w.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || kernel_size != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + (long)d * 8 * 4 + (long)num_filters * kernel_size * 4 + (long)num_filters * 4 + (long)2 * num_filters * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *conv_w = ptr; ptr += num_filters * kernel_size;
    float *conv_b = ptr; ptr += num_filters;
    float *linear_w = ptr; ptr += 2 * num_filters * C;
    float *linear_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * num_filters * sizeof(float));
    float *relu_out = malloc(d * num_filters * sizeof(float));
    float max_pool[8], avg_pool[8];
    float feat[16];
    float logits[2];
    int pad = kernel_size / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        for (int f = 0; f < num_filters; f++) {
            float bias = conv_b[f];
            const float *w = conv_w + f * kernel_size;
            for (int j = 0; j < d; j++) {
                float sum = bias;
                for (int ki = 0; ki < kernel_size; ki++) {
                    int idx = j + ki - pad;
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    sum += val * w[ki];
                }
                conv_out[f * d + j] = sum;
                relu_out[f * d + j] = sum > 0 ? sum : 0;
            }
        }

        for (int f = 0; f < num_filters; f++) {
            float maxv = relu_out[f * d];
            float sumv = 0;
            for (int j = 0; j < d; j++) {
                float v = relu_out[f * d + j];
                if (v > maxv) maxv = v;
                sumv += v;
            }
            max_pool[f] = maxv;
            avg_pool[f] = sumv / d;
        }

        for (int f = 0; f < num_filters; f++) {
            feat[f] = max_pool[f];
            feat[num_filters + f] = avg_pool[f];
        }

        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < 2 * num_filters; f++) sum += feat[f] * linear_w[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```