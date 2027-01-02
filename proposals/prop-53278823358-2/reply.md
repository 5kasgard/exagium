```hypothesis
A tiny CNN (8 filters, 3x3, padding=1) with global average pooling and a linear head.
The 8x8 ordinal pixels have spatial structure; a convolutional layer captures local patterns
with far fewer parameters than an MLP. Expect ~0.985 accuracy at <10k instructions/item.
Failure: accuracy <0.975 or instruction count >15k.
```
```python
"""CNN family for optdigits: 8x8 -> conv3x3(8) -> ReLU -> GAP -> linear(10).
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: magic 0x434E4E31, d=64, H=8, C=10; float32 conv_w[H][3][3], conv_b[H], fc_w[H][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 0.01, 1e-4, 64, 50
H, K = 8, 3          # 8 filters, 3x3 kernel
PAD = 1              # padding=1 keeps 8x8
D, C = 64, 10        # input bytes, classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, k=3, pad=1):
    """x: (N,1,8,8) -> (N,8,8,1,k,k) patches"""
    N, _, H, W = x.shape
    xp = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    patches = np.lib.stride_tricks.sliding_window_view(xp, (k,k), axis=(2,3))
    return patches.reshape(N, H, W, 1, k, k)  # (N,8,8,1,3,3)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D and card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    # normalize to [0,1] (max pixel 16)
    X = (X.astype(np.float32) / 16.0).reshape(N, 1, 8, 8)

    rng = np.random.default_rng(SEED)
    # init conv weights: He init for ReLU
    conv_w = rng.normal(0, math.sqrt(2.0 / (K*K)), (H, 1, K, K)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    # init fc weights: Xavier
    fc_w = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    patches = im2col(X)  # (N,8,8,1,3,3)

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = patches[idx]                 # (B,8,8,1,3,3)
            yy = y[idx]

            # forward conv
            # x: (B,8,8,1,3,3), conv_w: (H,1,3,3) -> (B,8,8,H)
            conv_out = np.einsum('bijklm,hklm->bijh', x, conv_w) + conv_b  # (B,8,8,H)
            relu_out = np.maximum(conv_out, 0)

            # global average pooling over 8x8 -> (B,H)
            gap = relu_out.mean(axis=(1,2))

            # linear
            logits = gap @ fc_w + fc_b  # (B,C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(yy)  # (B,C)

            # grad fc
            grad_fc_w = gap.T @ probs + L2 * fc_w
            grad_fc_b = probs.sum(axis=0)

            # grad gap
            grad_gap = probs @ fc_w.T  # (B,H)

            # grad relu
            grad_relu = grad_gap[:, None, None, :] * (conv_out > 0)  # (B,8,8,H)

            # grad conv
            # grad_relu: (B,8,8,H), x: (B,8,8,1,3,3) -> conv_w grad (H,1,3,3)
            grad_conv_w = np.einsum('bijh,bijklm->hklm', grad_relu, x) + L2 * conv_w
            grad_conv_b = grad_relu.sum(axis=(0,1,2))

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<4i", magic, D, H, C)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* CNN infer: ./infer weights.bin in.rec N
 * Input: 64 bytes (8x8, 0..16). Output: 1 byte class.
 * Weights: magic 0x434E4E31, d=64, H=8, C=10; float32 conv_w[H][3][3], conv_b[H], fc_w[H][C], fc_b[C]. */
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
    if (d != 64 || H != 8 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * (H * 3 * 3 + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *conv_w = p; p += H * 3 * 3;
    const float *conv_b = p; p += H;
    const float *fc_w = p; p += H * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(8 * 8 * H * sizeof(float));
    float *gap = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize input to float[8][8]
        float in[8][8];
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                in[r][c] = xi[r * 8 + c] / 16.0f;

        // conv + ReLU: 8 filters, 3x3, pad=1 -> 8x8xH
        for (int f = 0; f < H; f++) {
            const float *w = conv_w + f * 9;
            float b = conv_b[f];
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float sum = b;
                    for (int dr = -1; dr <= 1; dr++) {
                        for (int dc = -1; dc <= 1; dc++) {
                            int rr = r + dr, cc = c + dc;
                            if (rr >= 0 && rr < 8 && cc >= 0 && cc < 8) {
                                sum += in[rr][cc] * w[(dr + 1) * 3 + (dc + 1)];
                            }
                        }
                    }
                    conv_out[(r * 8 + c) * H + f] = sum > 0 ? sum : 0;
                }
            }
        }

        // global average pooling over 8x8 -> H
        for (int f = 0; f < H; f++) {
            float s = 0;
            for (int idx = 0; idx < 64; idx++) s += conv_out[idx * H + f];
            gap[f] = s / 64.0f;
        }

        // linear: H -> C
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < H; f++) s += gap[f] * fc_w[f * C + c];
            logits[c] = s;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```