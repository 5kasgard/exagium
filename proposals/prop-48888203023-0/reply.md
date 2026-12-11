```hypothesis
Family: label-tinycnn — a tiny CNN (one 3×3 conv, 4 filters, ReLU, global average pool, linear) for 8×8 digit images.
Why: Optdigits has strong 2D spatial structure; a convolutional layer exploits local correlation with weight sharing, adding non-linearity
at low parameter count (90 params + 128 for per-pixel normalization). Expect ~97% dev accuracy (beating label-linear's 96.1%)
at ~6k Ir/item (between label-linear 5k and label-mlp16 8.7k). If dev accuracy ≤ 0.962, the spatial inductive bias doesn't help
at this scale and the family should be discarded.
```

```python
"""label-tinycnn: tiny CNN for 8x8 optdigits.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x434E4E31, d=64, H=4 (filters), C=10,
mean[64], inv_std[64], conv_w[4][3][3], conv_b[4], fc_w[4][10], fc_b[10] (all float32 LE)."""
import json, math, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 60


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = len(X_bytes)
    d, C = card["input"]["bytes"], card["classes"]  # 64, 10
    assert d == 64

    # Load into (N, 8, 8) float32
    X = np.zeros((N, 8, 8), dtype=np.float32)
    for i, rec in enumerate(X_bytes):
        X[i] = np.frombuffer(rec, dtype=np.uint8).reshape(8, 8).astype(np.float32)

    # Per-pixel normalization
    mean = X.mean(axis=0).astype(np.float32)          # (8,8)
    std = X.std(axis=0).astype(np.float32) + 1e-6
    inv_std = (1.0 / std).astype(np.float32)
    X_norm = (X - mean) * inv_std                      # (N,8,8)
    X_norm = X_norm[:, :, :, None]                     # (N,8,8,1)

    rng = np.random.default_rng(SEED)
    # Conv: 4 filters, 3x3, He init
    conv_w = rng.normal(0, math.sqrt(2.0 / 9), (4, 3, 3, 1)).astype(np.float32)
    conv_b = np.zeros(4, np.float32)
    # FC: 4 -> 10
    fc_w = rng.normal(0, math.sqrt(2.0 / 4), (4, 10)).astype(np.float32)
    fc_b = np.zeros(10, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    states = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):  # x: (B,8,8,1)
        B = x.shape[0]
        x_pad = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode='constant')
        windows = sliding_window_view(x_pad, (3, 3), axis=(1, 2))  # (B,8,8,3,3,1)
        windows = windows.reshape(B, 8, 8, 9)
        conv_out = np.einsum('bijm,fm->bijf', windows, conv_w.reshape(4, 9)) + conv_b  # (B,8,8,4)
        relu_out = np.maximum(conv_out, 0)
        pool = relu_out.mean(axis=(1, 2))  # (B,4)
        logits = pool @ fc_w + fc_b        # (B,10)
        return logits, relu_out, pool

    def loss_grad(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        grad = probs
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return grad

    n = N
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_norm[idx], y[idx]
            B = len(yb)

            logits, relu_out, pool = forward(xb)
            dlogits = loss_grad(logits, yb)

            # FC grads
            dfc_w = pool.T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_w.T  # (B,4)

            # Pooling grad -> (B,8,8,4)
            drelu = np.zeros_like(relu_out)
            for f in range(4):
                drelu[:, :, :, f] = dpool[:, f, None, None] / 64.0

            # ReLU grad
            drelu[relu_out == 0] = 0

            # Conv grads via im2col transpose
            xb_pad = np.pad(xb, ((0, 0), (1, 1), (1, 1), (0, 0)), mode='constant')
            windows = sliding_window_view(xb_pad, (3, 3), axis=(1, 2)).reshape(B, 8, 8, 9)
            dconv_w = np.einsum('bijm,bijf->fm', windows, drelu).reshape(4, 3, 3, 1) + L2 * conv_w
            dconv_b = drelu.sum(axis=(0, 1, 2))

            # Input grad (not needed for param update, but required for completeness if chaining)
            # Skip dx computation since we don't backprop further

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t = epoch * (n // BATCH) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = states[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    H = 4
    out = struct.pack("<4i", magic, d, H, C)
    out += mean.ravel().astype("<f4").tobytes()      # 64
    out += inv_std.ravel().astype("<f4").tobytes()   # 64
    out += conv_w.astype("<f4").tobytes()            # 4*3*3*1 = 36
    out += conv_b.astype("<f4").tobytes()            # 4
    out += fc_w.astype("<f4").tobytes()              # 4*10 = 40
    out += fc_b.astype("<f4").tobytes()              # 10
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights format (LE): magic=0x434E4E31, d=64, H=4, C=10,
 * mean[64], inv_std[64], conv_w[4][3][3], conv_b[4], fc_w[4][10], fc_b[10] (all float32). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], H = (int)hd[2], C = (int)hd[3];
    if (d != 64 || H != 4 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + 4*(64+64 + 4*3*3 + 4 + 4*10 + 10);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + 64;
    const float *conv_w = inv_std + 64;                    // [4][3][3]
    const float *conv_b = conv_w + 4*3*3;                  // [4]
    const float *fc_w = conv_b + 4;                        // [4][10]
    const float *fc_b = fc_w + 4*10;                       // [10]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64], padded[10][10], conv_out[8][8][4], pool[4], logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize to float
        for (int p = 0; p < 64; p++)
            in_f[p] = (xi[p] - mean[p]) * inv_std[p];

        // Pad to 10x10 (zero)
        memset(padded, 0, sizeof(padded));
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                padded[r+1][c+1] = in_f[r*8 + c];

        // Conv 3x3, 4 filters, padding=1 -> 8x8x4
        for (int f = 0; f < 4; f++) {
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float sum = conv_b[f];
                    for (int dr = 0; dr < 3; dr++) {
                        for (int dc = 0; dc < 3; dc++) {
                            float w = conv_w[((f*3 + dr)*3 + dc)];
                            sum += padded[r+dr][c+dc] * w;
                        }
                    }
                    conv_out[r][c][f] = sum > 0 ? sum : 0;  // ReLU fused
                }
            }
        }

        // Global average pool -> 4
        for (int f = 0; f < 4; f++) {
            float s = 0;
            for (int r = 0; r < 8; r++)
                for (int c = 0; c < 8; c++)
                    s += conv_out[r][c][f];
            pool[f] = s / 64.0f;
        }

        // FC 4->10
        for (int c = 0; c < 10; c++) {
            float s = fc_b[c];
            for (int f = 0; f < 4; f++)
                s += pool[f] * fc_w[f*10 + c];
            logits[c] = s;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < 10; c++)
            if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```