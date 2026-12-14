```hypothesis
Family: label-tinycnn — a tiny CNN (16 3×3 filters, ReLU, 6×6 valid conv, flatten, linear 576→10) with per-pixel z-scoring baked into weights.
Why: 8×8 digits have strong local spatial structure; convolutions exploit translation equivariance and need far fewer parameters than an MLP for similar accuracy. label-mlp16 (no spatial bias) reaches 97.7%; this should match or beat it while staying well under label-gbdt's cost.
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item > 25000 would show the spatial inductive bias doesn't help here or the model is too small/undertrained.
```
```python
"""Tiny CNN for 8x8 digit recognition: 16 3x3 filters, ReLU, flatten, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys
import numpy as np

NUM_FILTERS = 16
KERNEL_SIZE = 3
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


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
    d = card["input"]["bytes"]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-pixel z-scoring (ordinal features)
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    inv_std = 1.0 / std

    X = (X_bytes.astype(np.float32) - mean) * inv_std
    X = X.reshape(-1, 1, 8, 8)
    N = X.shape[0]

    # Conv weights: He init for ReLU
    fan_in = 1 * KERNEL_SIZE * KERNEL_SIZE
    W_conv = rng.normal(0, math.sqrt(2.0 / fan_in), size=(NUM_FILTERS, 1, KERNEL_SIZE, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, dtype=np.float32)

    # Linear layer
    oh = ow = 8 - KERNEL_SIZE + 1
    linear_in = NUM_FILTERS * oh * ow
    W_lin = rng.normal(0, math.sqrt(2.0 / linear_in), size=(linear_in, C)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        B = X_batch.shape[0]
        conv_out = np.zeros((B, NUM_FILTERS, oh, ow), dtype=np.float32)
        for h in range(NUM_FILTERS):
            for i in range(oh):
                for j in range(ow):
                    patch = X_batch[:, 0, i:i+KERNEL_SIZE, j:j+KERNEL_SIZE]
                    conv_out[:, h, i, j] = np.sum(patch * W_conv[h, 0], axis=(1, 2)) + b_conv[h]
        np.maximum(conv_out, 0, out=conv_out)
        flat = conv_out.reshape(B, -1)
        logits = flat @ W_lin + b_lin
        return logits, flat, conv_out

    def softmax_grad(logits, y_batch):
        B = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(max_epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X[idx]
            y_batch = y[idx]

            logits, flat, conv_out = forward(X_batch)
            grad_logits = softmax_grad(logits, y_batch)

            grad_W_lin = flat.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)

            grad_flat = grad_logits @ W_lin.T
            grad_conv_out = grad_flat.reshape(B, NUM_FILTERS, oh, ow)
            grad_conv_out[conv_out == 0] = 0

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for h in range(NUM_FILTERS):
                for i in range(oh):
                    for j in range(ow):
                        grad_val = grad_conv_out[:, h, i, j]
                        patch = X_batch[:, 0, i:i+KERNEL_SIZE, j:j+KERNEL_SIZE]
                        grad_W_conv[h, 0] += (grad_val[:, None, None] * patch).sum(axis=0)
                        grad_b_conv[h] += grad_val.sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save: magic, d, H, C, kh, kw; mean[d], inv_std[d]; W_conv[H*kh*kw], b_conv[H]; W_lin[linear_in*C], b_lin[C]
    magic = 0x434E4E31  # 'CNN1' LE
    out = struct.pack("<6i", magic, d, NUM_FILTERS, C, KERNEL_SIZE, KERNEL_SIZE)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Tiny CNN for 8x8 digits: ./infer weights.bin in.rec N
 * Conv 3x3, 16 filters, ReLU, flatten, linear 576->10. */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], kh = hd[4], kw = hd[5];
    if (d != 64 || kh != 3 || kw != 3 || H != 16 || C != 10) {
        fprintf(stderr, "unexpected dims\n"); return 3;
    }
    int oh = 8 - kh + 1;
    int ow = 8 - kw + 1;
    int linear_in = H * oh * ow;

    long expected = 24 + 4L * (d * 2 + H * kh * kw + H + linear_in * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 6);
    const float *inv_std = mean + d;
    const float *W_conv = inv_std + d;
    const float *b_conv = W_conv + H * kh * kw;
    const float *W_lin = b_conv + H;
    const float *b_lin = W_lin + linear_in * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * H * oh * ow);
    float *flat = malloc(sizeof(float) * linear_in);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            input[j] = (xi[j] - mean[j]) * inv_std[j];
        }

        for (int h = 0; h < H; h++) {
            const float *w = W_conv + h * kh * kw;
            for (int oy = 0; oy < oh; oy++) {
                for (int ox = 0; ox < ow; ox++) {
                    float acc = b_conv[h];
                    for (int ky = 0; ky < kh; ky++) {
                        for (int kx = 0; kx < kw; kx++) {
                            int iy = oy + ky;
                            int ix = ox + kx;
                            acc += input[iy * 8 + ix] * w[ky * kw + kx];
                        }
                    }
                    conv_out[h * oh * ow + oy * ow + ox] = acc > 0.0f ? acc : 0.0f;
                }
            }
        }

        memcpy(flat, conv_out, sizeof(float) * linear_in);

        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int k = 0; k < linear_in; k++) {
                acc += flat[k] * W_lin[k * C + c];
            }
            scores[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```