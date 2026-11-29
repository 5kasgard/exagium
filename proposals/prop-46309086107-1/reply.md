```hypothesis
A tiny CNN (8 3×3 filters, ReLU, global average pooling, linear 8→10) exploits the 2D structure of 8×8 digits.
With ~170 parameters and ~5k FLOPs/item it should surpass label-linear's 0.961 accuracy while staying near its 400 ns/item cost.
Failure: dev accuracy ≤ 0.962 or latency > 2× label-linear.
```

```python
"""label-tinycnn: 8x8 digit CNN with 8 3x3 filters, ReLU, GAP, linear 8->10.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
FILTERS, KERNEL, CLASSES = 8, 3, 10
PAD = 1
IN_H, IN_W, IN_C = 8, 8, 1
OUT_H, OUT_W = IN_H, IN_W  # padding=1, stride=1
PATCH_DIM = KERNEL * KERNEL * IN_C  # 9
NUM_PATCHES = OUT_H * OUT_W  # 64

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
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Precompute patch indices for im2col/col2im on padded 10x10 (flattened 100)
    patch_idx = np.zeros((NUM_PATCHES, PATCH_DIM), dtype=np.int32)
    for i in range(OUT_H):
        for j in range(OUT_W):
            p = i * OUT_W + j
            idx = 0
            for di in range(KERNEL):
                for dj in range(KERNEL):
                    pi, pj = i + di, j + dj
                    patch_idx[p, idx] = pi * (IN_W + 2*PAD) + pj
                    idx += 1

    # Normalize input to [0,1]
    Xf = X.astype(np.float32) / 16.0

    # He init
    conv_w = (rng.normal(0, math.sqrt(2.0 / PATCH_DIM), (PATCH_DIM, FILTERS))).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    fc_w   = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, CLASSES))).astype(np.float32)
    fc_b   = np.zeros(CLASSES, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xf[idx]                 # (m, 64)
            yb = y[idx]
            m = xb.shape[0]

            # ---- Forward ----
            # Pad to (m, 10, 10) -> flatten to (m, 100)
            xb_pad = np.pad(xb.reshape(m, IN_H, IN_W), ((0,0),(PAD,PAD),(PAD,PAD)), mode='constant').reshape(m, 100)
            # im2col: (m, 64, 9)
            xb_col = xb_pad[:, patch_idx]   # advanced indexing
            # Conv: (m, 64, 9) @ (9, 8) -> (m, 64, 8)
            conv_out = xb_col @ conv_w + conv_b
            h = np.maximum(conv_out, 0, dtype=np.float32)
            # Global average pooling: (m, 8)
            pool = h.mean(axis=1)
            # Linear: (m, 8) @ (8, 10) -> (m, 10)
            logits = pool @ fc_w + fc_b

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            dlogits = (probs / m).astype(np.float32)

            # ---- Backward ----
            # fc
            dfc_w = pool.T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_w.T                        # (m, 8)

            # GAP backward: divide by 64, broadcast to (m, 64, 8)
            dh = (dpool[:, None, :] / NUM_PATCHES).astype(np.float32)

            # ReLU
            dconv_out = dh * (conv_out > 0)

            # Conv bias
            dconv_b = dconv_out.sum(axis=(0,1))

            # Conv weights: (9, 64) @ (m, 64, 8) -> sum over m -> (9, 8)
            dconv_w = np.zeros_like(conv_w)
            for i in range(m):
                dconv_w += xb_col[i].T @ dconv_out[i]
            dconv_w += L2 * conv_w

            # Input gradient: col2im
            dconv_out_flat = dconv_out.reshape(-1, PATCH_DIM)          # (m*64, 9)
            patch_idx_tiled = np.tile(patch_idx, (m, 1))               # (m*64, 9)
            dxb_pad = np.zeros((m, 100), np.float32)
            for k in range(PATCH_DIM):
                np.add.at(dxb_pad, patch_idx_tiled[:, k], dconv_out_flat[:, k])
            # Remove padding
            dxb_pad = dxb_pad.reshape(m, IN_H+2*PAD, IN_W+2*PAD)
            dxb = dxb_pad[:, PAD:-PAD, PAD:-PAD].reshape(m, 64) / 16.0  # not used further

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m1, v1 = state[i]
                m1 *= 0.9; m1 += 0.1 * gr
                v1 *= 0.999; v1 += 0.001 * gr * gr
                m1_hat = m1 / (1 - 0.9 ** t)
                v1_hat = v1 / (1 - 0.999 ** t)
                p -= LR * m1_hat / (np.sqrt(v1_hat) + 1e-8)

    # ---- Export weights ----
    # Magic 0x434E4E31 ('CNN1'), d=64, H=8, C=10
    # Order: conv_w[9][8], conv_b[8], fc_w[8][10], fc_b[10] (all float32 little-endian)
    magic = 0x434E4E31
    header = struct.pack("<4i", magic, d, FILTERS, CLASSES)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn infer.c: ./infer weights.bin in.rec N
 * 8x8 digit CNN: 8 3x3 filters, ReLU, GAP, linear 8->10. Output: class byte. */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 8 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (9*8 + 8 + 8*10 + 10);  // 16 + 4*170 = 696
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *conv_w = p; p += 9*8;
    const float *conv_b = p; p += 8;
    const float *fc_w   = p; p += 8*10;
    const float *fc_b   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize to float[64]
        float in[64];
        for (int j = 0; j < 64; j++) in[j] = xi[j] / 16.0f;

        // Pad to 10x10 (100 floats)
        float pad[100] = {0};
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                pad[(r+1)*10 + (c+1)] = in[r*8 + c];

        // Conv + ReLU: 8 filters, 3x3, 64 positions
        float conv_out[8][64]; // [filter][pos]
        for (int f = 0; f < 8; f++) {
            for (int pos_idx = 0; pos_idx < 64; pos_idx++) {
                int r = pos_idx / 8, c = pos_idx % 8;
                float sum = conv_b[f];
                for (int dr = 0; dr < 3; dr++) {
                    for (int dc = 0; dc < 3; dc++) {
                        float v = pad[(r+dr)*10 + (c+dc)];
                        sum += v * conv_w[(dr*3 + dc)*8 + f];
                    }
                }
                conv_out[f][pos_idx] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling: 8 values
        float pool[8];
        for (int f = 0; f < 8; f++) {
            float s = 0;
            for (int p = 0; p < 64; p++) s += conv_out[f][p];
            pool[f] = s / 64.0f;
        }

        // Linear 8->10
        float scores[10];
        for (int c = 0; c < 10; c++) {
            float s = fc_b[c];
            for (int f = 0; f < 8; f++) s += pool[f] * fc_w[f*10 + c];
            scores[c] = s;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < 10; c++)
            if (scores[c] > scores[best]) best = c;

        put_rec(stdout, &best, 1);
    }
    return 0;
}
```