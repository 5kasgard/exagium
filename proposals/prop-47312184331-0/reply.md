```hypothesis
Family: label-conv1, a tiny CNN with one 3×3 convolutional layer (4 filters), ReLU, global average pooling, and a linear head.
Why: Optdigits is an 8×8 grid; convolutions exploit 2D translation invariance that flat linear models ignore, so accuracy should exceed label-linear's 96.13% while the model stays tiny (90 float32 weights) and fast (~1.5k FLOPs/item, well below label-linear's 5k Ir/item).
Failure signal: dev accuracy ≤ 96.13% or instructions/item ≥ 5058.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 4
KERNEL = 3
IN_H = 8
IN_W = 8
OUT_H = IN_H - KERNEL + 1
OUT_W = IN_W - KERNEL + 1
NUM_CLASSES = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x):
    n = x.shape[0]
    patches = np.zeros((n, OUT_H * OUT_W, KERNEL * KERNEL), dtype=np.float32)
    for i in range(OUT_H):
        for j in range(OUT_W):
            patches[:, i * OUT_W + j] = x[:, i:i + KERNEL, j:j + KERNEL].reshape(n, -1)
    return patches


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    X = (X_bytes.astype(np.float32) / 16.0).reshape(-1, IN_H, IN_W)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    X_col = im2col(X)  # (n, 36, 9)

    fan_in = KERNEL * KERNEL
    W_conv = rng.uniform(-1, 1, (NUM_FILTERS, KERNEL, KERNEL)).astype(np.float32) * math.sqrt(6.0 / fan_in)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    W_fc = rng.uniform(-1, 1, (NUM_FILTERS, NUM_CLASSES)).astype(np.float32) * math.sqrt(6.0 / NUM_FILTERS)
    b_fc = np.zeros(NUM_CLASSES, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_col = X_col[idx]
            yy = y[idx]
            b = len(yy)

            W_conv_mat = W_conv.reshape(NUM_FILTERS, -1).T  # (9, F)
            conv_out = x_col @ W_conv_mat + b_conv  # (b, 36, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)  # (b, F)
            logits = pool_out @ W_fc + b_fc  # (b, C)

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            grad_W_fc = pool_out.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_fc.T  # (b, F)

            grad_relu = grad_pool[:, None, :] / 36.0  # (b, 1, F)
            grad_conv = grad_relu * (conv_out > 0)

            grad_W_conv_mat = np.transpose(x_col, (0, 2, 1)) @ grad_conv  # (b,9,36)@(b,36,F)->(b,9,F)
            grad_W_conv_mat = grad_W_conv_mat.sum(axis=0) + L2 * W_conv_mat  # (9, F)
            grad_W_conv = grad_W_conv_mat.T.reshape(NUM_FILTERS, KERNEL, KERNEL)
            grad_b_conv = grad_conv.sum(axis=(0, 1))

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    out = struct.pack("<6i", 0x434F4E56, 64, NUM_FILTERS, NUM_CLASSES, KERNEL, IN_H)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3], K = hd[4], H = hd[5];
    if (d != 64 || K != 3 || H != 8 || C != 10 || F <= 0 || F > 16) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 24 + 4L * (F * K * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 6);
    const float *W_conv = ptr; ptr += F * K * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_fc = ptr; ptr += F * C;
    const float *b_fc = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int f = 0; f < F; f++) {
            float sum_pool = 0.0f;
            for (int oy = 0; oy < 6; oy++) {
                for (int ox = 0; ox < 6; ox++) {
                    float acc = b_conv[f];
                    for (int ky = 0; ky < 3; ky++) {
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = oy + ky;
                            int ix = ox + kx;
                            float val = xi[iy * 8 + ix] / 16.0f;
                            float w = W_conv[(f * 3 + ky) * 3 + kx];
                            acc += val * w;
                        }
                    }
                    if (acc < 0.0f) acc = 0.0f;
                    sum_pool += acc;
                }
            }
            pool_out[f] = sum_pool / 36.0f;
        }

        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            for (int f = 0; f < F; f++) acc += pool_out[f] * W_fc[f * C + c];
            logits[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(pool_out);
    free(logits);
    return 0;
}
```