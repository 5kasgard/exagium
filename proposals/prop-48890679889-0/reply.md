```hypothesis
Family: label-cnn (tiny 1-layer CNN on 8x8 grid). Why: optdigits are 8x8 images; a CNN with 3x3 kernels exploits spatial locality that linear models ignore. ~300 params (8 filters, GAP, linear) train in seconds; inference ~3k FLOPs/item. Failure: dev accuracy ≤ 0.9613 (label-linear) or inference cost > 10k Ir/item.
```

```python
"""label-cnn: tiny 1-layer CNN for 8x8 ordinal images.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-pixel z-score -> 8x8 -> pad1 -> 3x3 conv (H filters) -> ReLU -> GAP -> linear (C) -> softmax.
Exported: magic 0x434E4E31, d=64, H, C; float32 mean[64], std[64], conv_w[H*9], conv_b[H], fc_w[H*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

H = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col_indices():
    """Return (64,9) indices into flattened 10x10 padded grid for each 3x3 patch at 8x8 positions."""
    idx = np.zeros((64, 9), dtype=np.int32)
    for i in range(8):
        for j in range(8):
            p = i * 8 + j
            k = 0
            for di in range(3):
                for dj in range(3):
                    # padded coordinates: (1+i+di, 1+j+dj) in 10x10
                    idx[p, k] = (1 + i + di) * 10 + (1 + j + dj)
                    k += 1
    return idx


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-pixel normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n,64)

    # Precompute im2col indices
    idx = im2col_indices()  # (64,9)

    # Initialize weights
    # conv: H filters, 3x3 = 9 weights each
    W_conv = (rng.normal(0, math.sqrt(2.0 / 9), (H, 9)).astype(np.float32))
    b_conv = np.zeros(H, np.float32)
    # fc: H -> C
    W_fc = (rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32))
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_b = order[s:s + BATCH]
            x = Xn[idx_b]          # (B,64)
            yy = y[idx_b]          # (B,)
            B = x.shape[0]

            # Forward
            # im2col: (B,64,9)
            x_col = x[:, idx.ravel()].reshape(B, 64, 9)
            # conv: (B,64,H)
            conv = np.einsum('bij,hj->bih', x_col, W_conv) + b_conv[None, None, :]
            relu = np.maximum(conv, 0)
            # GAP: (B,H)
            gap = relu.mean(axis=1)
            # logits: (B,C)
            logits = gap @ W_fc + b_fc

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            d_logits = probs / B  # (B,C)

            # Backprop
            # fc
            d_W_fc = gap.T @ d_logits + L2 * W_fc
            d_b_fc = d_logits.sum(axis=0)
            # gap
            d_gap = d_logits @ W_fc.T  # (B,H)

            # conv + relu
            d_relu = d_gap[:, :, None] / 64.0  # (B,H,1) broadcast to (B,H,64)
            d_conv = d_relu * (conv > 0)       # (B,H,64)
            # W_conv: sum over batch and spatial
            # x_col: (B,64,9), d_conv: (B,H,64) -> d_W_conv: (H,9)
            d_W_conv = np.einsum('bij,bhk->hjk', x_col, d_conv).sum(axis=2) + L2 * W_conv
            d_b_conv = d_conv.sum(axis=(0, 1))

            grads = [d_W_conv, d_b_conv, d_W_fc, d_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, H, C
    out = struct.pack("<4i", 0x434E4E31, d, H, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (8x8 ordinal). Output: 1-byte class.
 * Weights: magic 0x434E4E31, d=64, H, C; float32 mean[64], std[64], conv_w[H*9], conv_b[H], fc_w[H*C], fc_b[C]. */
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
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || C != 10 || H <= 0 || H > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (64 + 64 + 9 * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + 64;
    const float *conv_w = std + 64;
    const float *conv_b = conv_w + 9 * H;
    const float *fc_w = conv_b + H;
    const float *fc_b = fc_w + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float padded[100], gap[16], logits[10]; /* H<=64, C=10 */

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* normalize and pad to 10x10 (indices 1..8, 1..8) */
        memset(padded, 0, sizeof(padded));
        for (int j = 0; j < 64; j++) {
            float v = (xi[j] - mean[j]) / std[j];
            int r = j / 8, c = j % 8;
            padded[(r + 1) * 10 + (c + 1)] = v;
        }

        /* conv + ReLU + GAP per filter */
        for (int h = 0; h < H; h++) {
            float sum = 0.0f;
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float acc = conv_b[h];
                    for (int di = 0; di < 3; di++) {
                        for (int dj = 0; dj < 3; dj++) {
                            float w = conv_w[h * 9 + di * 3 + dj];
                            acc += padded[(r + di) * 10 + (c + dj)] * w;
                        }
                    }
                    if (acc > 0.0f) sum += acc;
                }
            }
            gap[h] = sum / 64.0f;
        }

        /* linear */
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int h = 0; h < H; h++) acc += gap[h] * fc_w[h * C + c];
            logits[c] = acc;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```