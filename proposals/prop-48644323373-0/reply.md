```hypothesis
Family: label-conv3x3 — a single 3×3 valid convolution (8 filters), ReLU, global average pooling, and a linear classifier. The 8×8 digit images have strong local spatial structure (strokes, loops) that weight-sharing convolutions capture with far fewer parameters than an MLP. Training uses Adam (lr=1e-3, L2=1e-4, 100 epochs, batch 64) with fixed seed 1. Expected dev accuracy >0.97 at ~10k Ir/item (between label-linear 5k and label-mlp16 9k). Failure if accuracy ≤0.965 or Ir/item >15000.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 100
N_FILTERS, KERNEL = 8, 3
IN_H, IN_W = 8, 8
OUT_H, OUT_W = IN_H - KERNEL + 1, IN_W - KERNEL + 1  # 6, 6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64).astype(np.float32)
    y = np.frombuffer(b"".join(records(sys.argv[3])), dtype=np.uint8).astype(np.int64)
    X = (X / 16.0).reshape(-1, 1, IN_H, IN_W)  # (N,1,8,8)
    N, C = X.shape[0], card["classes"]
    rng = np.random.default_rng(SEED)

    # He init for ReLU
    W_conv = rng.normal(0, math.sqrt(2.0 / (1 * KERNEL * KERNEL)), (N_FILTERS, 1, KERNEL, KERNEL)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps, t = 0.9, 0.999, 1e-8, 0

    for _ in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X[idx], y[idx]
            B = x.shape[0]

            # Forward conv (valid, no padding)
            conv_out = np.zeros((B, N_FILTERS, OUT_H, OUT_W), np.float32)
            for b in range(B):
                for f in range(N_FILTERS):
                    for i in range(OUT_H):
                        for j in range(OUT_W):
                            patch = x[b, 0, i:i+KERNEL, j:j+KERNEL]
                            conv_out[b, f, i, j] = np.sum(patch * W_conv[f, 0]) + b_conv[f]

            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=(2, 3))  # (B, N_FILTERS)
            logits = pool_out @ W_lin + b_lin

            # Softmax CE gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B

            # Backward linear
            grad_W_lin = pool_out.T @ probs + L2 * W_lin
            grad_b_lin = probs.sum(axis=0)

            # Backward pool -> relu -> conv
            grad_pool = probs @ W_lin.T  # (B, N_FILTERS)
            grad_relu = grad_pool[:, :, None, None] / (OUT_H * OUT_W)
            grad_conv = grad_relu * (conv_out > 0)

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for b in range(B):
                for f in range(N_FILTERS):
                    grad_b_conv[f] += grad_conv[b, f].sum()
                    for i in range(OUT_H):
                        for j in range(OUT_W):
                            patch = x[b, 0, i:i+KERNEL, j:j+KERNEL]
                            grad_W_conv[f, 0] += patch * grad_conv[b, f, i, j]
            grad_W_conv += L2 * W_conv

            # Adam update
            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export: magic, d, n_filters, kernel, C, then floats (conv_w, conv_b, lin_w, lin_b)
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, 64, N_FILTERS, KERNEL, C)
    weight_data = np.concatenate([
        W_conv.ravel(), b_conv.ravel(), W_lin.ravel(), b_lin.ravel()
    ]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + weight_data)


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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_filters = hd[2], kernel = hd[3], C = hd[4];
    if (d != 64 || kernel != 3 || n_filters != 8 || C != 10 ||
        nw != 20 + 4 * (n_filters * 1 * 3 * 3 + n_filters + n_filters * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *p = (const float *)(hd + 5);
    const float *W_conv = p; p += n_filters * 1 * 3 * 3;
    const float *b_conv = p; p += n_filters;
    const float *W_lin = p; p += n_filters * C;
    const float *b_lin = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float pool_out[8];
        for (int f = 0; f < n_filters; f++) {
            float sum = 0.0f;
            for (int oy = 0; oy < 6; oy++) {
                for (int ox = 0; ox < 6; ox++) {
                    float acc = b_conv[f];
                    for (int ky = 0; ky < 3; ky++) {
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = oy + ky, ix = ox + kx;
                            float pixel = xi[iy * 8 + ix] / 16.0f;
                            float w = W_conv[(f * 9) + ky * 3 + kx];
                            acc += pixel * w;
                        }
                    }
                    if (acc > 0.0f) sum += acc;
                }
            }
            pool_out[f] = sum / 36.0f;
        }

        float scores[10];
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int f = 0; f < n_filters; f++) acc += pool_out[f] * W_lin[f * C + c];
            scores[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```