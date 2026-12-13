```hypothesis
Family: label-cnn (tiny 1-conv-layer CNN with global average pooling).
Why: The 8x8 optdigits have clear 2D spatial structure; a 3x3 convolution with 8 filters captures local strokes, and global average pooling yields a tiny 8-d representation before the final linear layer. This should surpass label-linear (0.9613) while keeping inference cost low (≈5k multiply-adds/item vs 640 for linear).
Failure signal: If dev accuracy ≤ 0.965 or instructions/item > 15000, the model is not a worthwhile trade-off.
```

```python
"""label-cnn: tiny CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: input 1x8x8 -> Conv(8 filters, 3x3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(10).
Exported weights.bin: magic 0x434E4E31, d=64, H=8, C=10, then float32 arrays:
  mean[64], std[64], conv_w[8][3][3], conv_b[8], fc_w[8][10], fc_b[10]."""
import json, math, struct, sys

import numpy as np

H = 8          # number of filters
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # per-feature z-score (same as label-linear)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32).reshape(n, 1, 8, 8)

    # parameters
    conv_w = (rng.uniform(-1, 1, (H, 1, 3, 3)) * math.sqrt(6.0 / 9)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    fc_w   = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    fc_b   = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (b,1,8,8)
        b = x.shape[0]
        # conv
        out = np.zeros((b, H, 8, 8), np.float32)
        for f in range(H):
            for i in range(8):
                for j in range(8):
                    # pad=1
                    s = conv_b[f]
                    for di in range(3):
                        for dj in range(3):
                            ii, jj = i + di - 1, j + dj - 1
                            if 0 <= ii < 8 and 0 <= jj < 8:
                                s += x[:, 0, ii, jj] * conv_w[f, 0, di, dj]
                    out[:, f, i, j] = s
        # ReLU
        np.maximum(out, 0, out=out)
        # global average pool
        gap = out.mean(axis=(2, 3))          # (b, H)
        # linear
        logits = gap @ fc_w + fc_b           # (b, C)
        return logits, gap, out

    def softmax_cross_entropy_grad(logits, y):
        # logits: (b, C), y: (b,)
        b = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(b), y] -= 1.0
        return (probs / b).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, gap, conv_out = forward(xb)
            g_logits = softmax_cross_entropy_grad(logits, yb)          # (b, C)

            # fc gradients
            g_fc_w = gap.T @ g_logits + L2 * fc_w                      # (H, C)
            g_fc_b = g_logits.sum(axis=0)                              # (C,)

            # backprop through gap
            g_gap = g_logits @ fc_w.T                                  # (b, H)

            # backprop through ReLU and conv
            g_conv_out = np.zeros_like(conv_out)
            for f in range(H):
                g_conv_out[:, f, :, :] = g_gap[:, f, None, None] / 64.0  # avg pool gradient
            g_conv_out[conv_out == 0] = 0.0                            # ReLU gradient

            # conv gradients
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(H):
                g_conv_b[f] = g_conv_out[:, f, :, :].sum()
                for di in range(3):
                    for dj in range(3):
                        ii, jj = di - 1, dj - 1
                        if 0 <= ii < 8 and 0 <= jj < 8:
                            g_conv_w[f, 0, di, dj] = (xb[:, 0, ii, jj] * g_conv_out[:, f, :, :]).sum()
            g_conv_w += L2 * conv_w

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<4i", magic, d, H, C)
    out += mean.tobytes() + std.tobytes()
    out += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 row-major). Output: 1 byte class index. */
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
    long expected = 16 + 4L * (2*d + H*9 + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *conv_w = p; p += H * 9;
    const float *conv_b = p; p += H;
    const float *fc_w   = p; p += H * C;
    const float *fc_b   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in[64], conv_out[8][8][8], gap[8], logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize
        for (int j = 0; j < 64; j++) in[j] = (xi[j] - mean[j]) / std[j];

        // conv + ReLU
        for (int f = 0; f < H; f++) {
            for (int y = 0; y < 8; y++) {
                for (int x_ = 0; x_ < 8; x_++) {
                    float s = conv_b[f];
                    for (int di = 0; di < 3; di++) {
                        for (int dj = 0; dj < 3; dj++) {
                            int ii = y + di - 1, jj = x_ + dj - 1;
                            if (ii >= 0 && ii < 8 && jj >= 0 && jj < 8) {
                                s += in[ii * 8 + jj] * conv_w[(f * 3 + di) * 3 + dj];
                            }
                        }
                    }
                    conv_out[f][y][x_] = s > 0 ? s : 0;
                }
            }
        }

        // global average pool
        for (int f = 0; f < H; f++) {
            float sum = 0;
            for (int y = 0; y < 8; y++)
                for (int x_ = 0; x_ < 8; x_++)
                    sum += conv_out[f][y][x_];
            gap[f] = sum / 64.0f;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < H; f++) s += gap[f] * fc_w[f * C + c];
            logits[c] = s;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```