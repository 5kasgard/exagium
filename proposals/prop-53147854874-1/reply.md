```hypothesis
A tiny 1-layer CNN (label-cnn1) exploits the 8x8 spatial structure of optdigits: 16 3x3 filters + ReLU + global average pooling + 10-way linear. This inductive bias should surpass GBDT (0.9791) on vision-like data while staying ~20k Ir/item (between label-mlp16 and label-gbdt). Failure: dev accuracy ≤ 0.977 or Ir/item ≥ 40k.
```
```python
"""label-cnn1: tiny CNN for 8x8 ordinal images. python3 -s -P train.py card.json train.in train.key weights.bin
Conv(1->16, 3x3, pad=1) -> ReLU -> GAP -> FC(16->10). Per-pixel z-score normalization. Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1."""
import json, math, struct, sys

import numpy as np

H, K = 16, 3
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
    C = card["classes"]
    d = X.shape[1]
    assert d == 64 and K == 3

    rng = np.random.default_rng(SEED)

    # Per-pixel normalization (fixed, not learned)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd).reshape(-1, 1, 8, 8)  # NCHW

    # He init for conv, Xavier for FC
    W1 = (rng.normal(0, math.sqrt(2.0 / (1 * K * K)), (H, 1, K, K))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]           # (b,1,8,8)
            yy = y[idx]           # (b,)
            bsz = x.shape[0]

            # Pad 1 on H,W
            xp = np.pad(x, ((0,0),(0,0),(1,1),(1,1)), mode='constant')  # (b,1,10,10)
            # im2col via sliding window
            patches = np.lib.stride_tricks.sliding_window_view(xp, (K, K), axis=(2,3))  # (b,1,8,8,K,K)
            patches = patches.reshape(bsz, 8*8, K*K)                    # (b,64,9)
            patches = patches.transpose(1, 0, 2).reshape(64*bsz, 9)     # (64*b,9)

            # Conv
            W1_flat = W1.reshape(H, 9)                                  # (H,9)
            conv = patches @ W1_flat.T + b1                             # (64*b, H)
            conv = conv.reshape(64, bsz, H).transpose(1, 2, 0)          # (b, H, 64)
            # ReLU
            h = np.maximum(conv, 0)
            # GAP
            gap = h.mean(axis=2)                                        # (b, H)
            # FC
            logits = gap @ W2 + b2                                      # (b, C)

            # Softmax + CE grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grads_logits = (probs / bsz).astype(np.float32)             # (b, C)

            # FC grads
            gW2 = gap.T @ grads_logits + L2 * W2                        # (H, C)
            gb2 = grads_logits.sum(axis=0)                              # (C,)
            ggap = grads_logits @ W2.T                                  # (b, H)

            # GAP grad (uniform)
            gh = (ggap[:, :, None] / 64.0).astype(np.float32)           # (b, H, 1)
            # ReLU grad
            gh *= (conv > 0).astype(np.float32)                         # (b, H, 64)
            # Conv grads
            gh_flat = gh.transpose(2, 0, 1).reshape(64*bsz, H)          # (64*b, H)
            gW1_flat = patches.T @ gh_flat + L2 * W1_flat               # (9, H)
            gW1 = gW1_flat.T.reshape(H, 1, K, K)
            gb1 = gh_flat.sum(axis=0)                                   # (H,)

            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, H, C, K; float32 mu[d], sd[d], W1[H*K*K], b1[H], W2[H*C], b2[C]
    magic = 0x434E4E31  # 'CNN1' little-endian
    header = struct.pack("<5i", magic, d, H, C, K)
    body = (mu.tobytes() + sd.tobytes() +
            W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1 infer: ./infer weights.bin in.rec N
 * 8x8 ordinal input -> per-pixel z-score -> Conv(1->16,3x3,pad=1) -> ReLU -> GAP -> FC(16->10) -> argmax.
 * Weights: magic 0x434E4E31, int32 d,H,C,K; float32 mu[d],sd[d], W1[H*K*K],b1[H], W2[H*C],b2[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (d != 64 || K != 3 || H <= 0 || H > 64 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    long expect = 20L + 4L * (2L*d + (long)H*K*K + H + (long)H*C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expect); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W1 = sd + d;
    const float *b1 = W1 + (long)H * K * K;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(H * 64 * sizeof(float));  // H x 64
    float *gap = malloc(H * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) in_norm[j] = (xi[j] - mu[j]) / sd[j];

        // Conv + ReLU (H filters, 3x3, pad=1 -> 8x8=64 positions)
        for (int h = 0; h < H; h++) {
            const float *w = W1 + h * 9;
            float *out_h = conv_out + h * 64;
            for (int oy = 0; oy < 8; oy++) {
                for (int ox = 0; ox < 8; ox++) {
                    float sum = b1[h];
                    for (int ky = 0; ky < 3; ky++) {
                        int iy = oy + ky - 1;
                        for (int kx = 0; kx < 3; kx++) {
                            int ix = ox + kx - 1;
                            if (iy >= 0 && iy < 8 && ix >= 0 && ix < 8) {
                                sum += in_norm[iy * 8 + ix] * w[ky * 3 + kx];
                            }
                        }
                    }
                    out_h[oy * 8 + ox] = sum > 0.0f ? sum : 0.0f;
                }
            }
        }

        // GAP
        for (int h = 0; h < H; h++) {
            float sum = 0.0f;
            const float *hp = conv_out + h * 64;
            for (int p = 0; p < 64; p++) sum += hp[p];
            gap[h] = sum / 64.0f;
        }

        // FC
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float gh = gap[h];
            const float *w2 = W2 + h * C;
            for (int c = 0; c < C; c++) scores[c] += gh * w2[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```