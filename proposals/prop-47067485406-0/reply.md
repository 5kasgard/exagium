```hypothesis
Family: label-conv (tiny 1-layer CNN). The 8×8 digit images have clear 2D spatial structure that linear models ignore. A single convolutional layer with 16 3×3 filters, ReLU, global average pooling, and a linear head adds only ~1.8 KiB weights and ~5k ops/item (≈10× label-linear) while exploiting translation equivariance. Expected dev accuracy ≥97% (vs label-linear 96.1%). Failure: accuracy ≤96.2% or inference cost >20k ops/item.
```

```python
import json, math, struct, sys

import numpy as np

FILTERS = 16
FILTER_SIZE = 3
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 50
INPUT_H, INPUT_W = 8, 8
OUTPUT_H = INPUT_H - FILTER_SIZE + 1
OUTPUT_W = INPUT_W - FILTER_SIZE + 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N, D = X.shape
    assert D == 64

    X_f = X.astype(np.float32)
    mu = X_f.mean(axis=0)
    std = X_f.std(axis=0)
    std[std == 0] = 1.0
    X_n = (X_f - mu) / std
    X_img = X_n.reshape(N, INPUT_H, INPUT_W)

    rng = np.random.default_rng(SEED)
    fan_in = FILTER_SIZE * FILTER_SIZE
    W_conv = rng.normal(0, np.sqrt(2.0 / fan_in), size=(FILTERS, FILTER_SIZE, FILTER_SIZE)).astype(np.float32)
    b_conv = np.zeros(FILTERS, dtype=np.float32)
    W_cls = rng.normal(0, np.sqrt(2.0 / FILTERS), size=(FILTERS, C)).astype(np.float32)
    b_cls = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_cls, b_cls]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X_img[idx]
            yy = y[idx]
            B = len(idx)

            conv_out = np.zeros((B, OUTPUT_H, OUTPUT_W, FILTERS), dtype=np.float32)
            for f in range(FILTERS):
                for i in range(OUTPUT_H):
                    for j in range(OUTPUT_W):
                        patch = x[:, i:i + FILTER_SIZE, j:j + FILTER_SIZE]
                        conv_out[:, i, j, f] = np.sum(patch * W_conv[f], axis=(1, 2)) + b_conv[f]

            h = np.maximum(conv_out, 0)
            pooled = h.mean(axis=(1, 2))
            logits = pooled @ W_cls + b_cls

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B

            grad_W_cls = pooled.T @ grad_logits + L2 * W_cls
            grad_b_cls = grad_logits.sum(axis=0)

            grad_pooled = grad_logits @ W_cls.T
            grad_h = grad_pooled[:, None, None, :] / (OUTPUT_H * OUTPUT_W)
            grad_h *= (conv_out > 0)

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(FILTERS):
                grad_b_conv[f] = grad_h[:, :, :, f].sum()
                for i in range(OUTPUT_H):
                    for j in range(OUTPUT_W):
                        patch = x[:, i:i + FILTER_SIZE, j:j + FILTER_SIZE]
                        grad_W_conv[f] += np.sum(patch * grad_h[:, i, j, f][:, None, None], axis=0)
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_cls, grad_b_cls]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434F4E56
    out = struct.pack("<4i", magic, D, FILTERS, C)
    out += mu.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_cls.astype("<f4").tobytes()
    out += b_cls.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 16 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + (long)d * 2 * 4 + (long)H * 9 * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *mu = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *W_conv = ptr; ptr += H * 9;
    const float *b_conv = ptr; ptr += H;
    const float *W_cls = ptr; ptr += H * C;
    const float *b_cls = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float img[64];
    float conv_out[6][6][16];
    float pooled[16];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) img[j] = (xi[j] - mu[j]) / std[j];

        for (int f = 0; f < H; f++) {
            const float *w = W_conv + f * 9;
            float bias = b_conv[f];
            for (int y = 0; y < 6; y++) {
                for (int x_ = 0; x_ < 6; x_++) {
                    float sum = bias;
                    for (int dy = 0; dy < 3; dy++) {
                        for (int dx = 0; dx < 3; dx++) {
                            int idx = (y + dy) * 8 + (x_ + dx);
                            sum += img[idx] * w[dy * 3 + dx];
                        }
                    }
                    conv_out[y][x_][f] = sum > 0 ? sum : 0;
                }
            }
        }

        for (int f = 0; f < H; f++) {
            float sum = 0;
            for (int y = 0; y < 6; y++)
                for (int x_ = 0; x_ < 6; x_++)
                    sum += conv_out[y][x_][f];
            pooled[f] = sum / 36.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_cls[c];
            for (int f = 0; f < H; f++) sum += pooled[f] * W_cls[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```