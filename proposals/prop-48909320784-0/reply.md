```hypothesis
A tiny CNN (label-cnn) with one 3×3 convolutional layer (8 filters), ReLU, global average pooling, and a linear head will exploit the 2D spatial structure of 8×8 digits. It has ~170 parameters and ~3000 ops/item (well below label-mlp16's 8685 Ir/item). If dev accuracy does not exceed 0.965, the spatial inductive bias is insufficient at this resolution.
```

```python
import json, math, struct, sys

import numpy as np

N_FILTERS = 8
FILTER_SIZE = 3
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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    X = (X_bytes.astype(np.float32) / 16.0).reshape(n, 8, 8)
    rng = np.random.default_rng(SEED)

    fan_in = FILTER_SIZE * FILTER_SIZE
    conv_w = rng.normal(0, math.sqrt(2.0 / fan_in), (N_FILTERS, FILTER_SIZE, FILTER_SIZE)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            B = len(idx)

            # Conv valid 3x3 -> 6x6
            conv_out = np.zeros((B, N_FILTERS, 6, 6), np.float32)
            for f in range(N_FILTERS):
                for i in range(6):
                    for j in range(6):
                        patch = x[:, i:i+3, j:j+3]
                        conv_out[:, f, i, j] = np.sum(patch * conv_w[f], axis=(1,2)) + conv_b[f]

            relu_out = np.maximum(conv_out, 0)
            gap_out = relu_out.mean(axis=(2,3))
            logits = gap_out @ fc_w + fc_b

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B

            grad_fc_w = gap_out.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ fc_w.T

            grad_relu = grad_gap[:, :, None, None] / 36.0
            grad_conv = grad_relu * (conv_out > 0)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(N_FILTERS):
                for i in range(6):
                    for j in range(6):
                        patch = x[:, i:i+3, j:j+3]
                        g = grad_conv[:, f, i, j][:, None, None]
                        grad_conv_w[f] += np.sum(patch * g, axis=0)
                grad_conv_b[f] = grad_conv[:, f].sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4E31
    out = struct.pack("<4i", magic, N_FILTERS, FILTER_SIZE, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_filters = hd[1], filter_size = hd[2], C = hd[3];
    if (n_filters <= 0 || filter_size != 3 || C <= 0 || C > 256) {
        fprintf(stderr, "bad weights params\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    const float *conv_w = p; p += n_filters * 3 * 3;
    const float *conv_b = p; p += n_filters;
    const float *fc_w = p; p += n_filters * C;
    const float *fc_b = p; p += C;
    if ((const unsigned char *)p - (const unsigned char *)hd != nw) {
        fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * n_filters * 6 * 6);
    float *gap_out = malloc(sizeof(float) * n_filters);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int f = 0; f < n_filters; f++) {
            for (int oy = 0; oy < 6; oy++) {
                for (int ox = 0; ox < 6; ox++) {
                    float sum = conv_b[f];
                    for (int ky = 0; ky < 3; ky++) {
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = oy + ky, ix = ox + kx;
                            float pixel = xi[iy * 8 + ix] / 16.0f;
                            float w = conv_w[(f * 3 + ky) * 3 + kx];
                            sum += pixel * w;
                        }
                    }
                    conv_out[(f * 6 + oy) * 6 + ox] = sum > 0.0f ? sum : 0.0f;
                }
            }
        }

        for (int f = 0; f < n_filters; f++) {
            float sum = 0.0f;
            for (int idx = 0; idx < 36; idx++) sum += conv_out[f * 36 + idx];
            gap_out[f] = sum / 36.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < n_filters; f++) sum += gap_out[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```