```hypothesis
We propose label-tinycnn: a 1-layer 1D CNN (16 filters, kernel 5) with global average pooling and a linear head.
The 64-sample windows contain local anomalies (spikes, level shifts, frequency changes) that a small convolutional
layer can detect better than a linear model on raw bytes. The model has ~130 trainable parameters plus per-position
normalization, so inference is extremely fast (≈5k multiply-adds per item). If dev accuracy does not exceed
label-linear by at least 1 percentage point, the hypothesis fails.
```

```python
"""label-tinycnn: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: per-position z-scoring -> Conv1D(1->16, kernel=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(16->2).
Exported weights: magic 0x314E4E43, d, C, kernel, H; float32 mean[d], std[d], conv_W[H][kernel], conv_b[H], lin_W[H][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
H = 16          # conv output channels
KERNEL = 5
PAD = KERNEL // 2
C = 2           # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std < 1e-6] = 1.0
    Xn = (Xf - mean) / std   # (n, d)

    # initialize weights
    # conv_W: (H, KERNEL)  -- He init for ReLU
    scale = math.sqrt(2.0 / KERNEL)
    conv_W = (rng.normal(0, scale, (H, KERNEL))).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    # linear_W: (H, C) -- Xavier
    scale2 = math.sqrt(2.0 / (H + C))
    lin_W = (rng.normal(0, scale2, (H, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, lin_W, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # im2col helper: given (B, d) -> (B, d, KERNEL) with zero padding
    def im2col(x):
        B = x.shape[0]
        xp = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')
        cols = np.lib.stride_tricks.sliding_window_view(xp, KERNEL, axis=1)  # (B, d, KERNEL)
        return cols

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]
            B = x.shape[0]

            # forward
            cols = im2col(x)                     # (B, d, KERNEL)
            conv_out = np.einsum('bdk,hk->bdh', cols, conv_W) + conv_b   # (B, d, H)
            relu_out = np.maximum(conv_out, 0)
            pool = relu_out.mean(axis=1)         # (B, H)
            logits = pool @ lin_W + lin_b        # (B, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B                  # (B, C)

            # backward
            dlin_W = pool.T @ dlogits            # (H, C)
            dlin_b = dlogits.sum(axis=0)         # (C,)
            dpool = dlogits @ lin_W.T            # (B, H)
            drelu = dpool[:, None, :] / d        # (B, d, H)
            drelu[conv_out <= 0] = 0
            dconv_W = np.einsum('bdh,bdk->hk', drelu, cols)   # (H, KERNEL)
            dconv_b = drelu.sum(axis=(0,1))      # (H,)

            # L2 regularization
            dconv_W += L2 * conv_W
            dlin_W += L2 * lin_W

            grads = [dconv_W, dconv_b, dlin_W, dlin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, C, KERNEL, H
    header = struct.pack("<5i", 0x314E4E43, d, C, KERNEL, H)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_W.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_W.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], KERNEL = hd[3], H = hd[4];
    if (d != 64 || C != 2 || KERNEL != 5 || H != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + (long)d * 2 * 4 + (long)H * KERNEL * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)H * KERNEL;
    const float *lin_W = conv_b + H;
    const float *lin_b = lin_W + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float padded[64 + 4];   // 64 + 2*2
    float conv_out[64][16];
    float pool[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and pad
        for (int p = 0; p < d; p++) {
            float val = (xi[p] - mean[p]) / std[p];
            padded[p + 2] = val;
        }
        padded[0] = padded[1] = 0.0f;
        padded[d+2] = padded[d+3] = 0.0f;

        // conv + ReLU
        for (int p = 0; p < d; p++) {
            for (int h = 0; h < H; h++) {
                float sum = conv_b[h];
                const float *w = conv_W + h * KERNEL;
                for (int kk = 0; kk < KERNEL; kk++) {
                    sum += padded[p + kk] * w[kk];
                }
                conv_out[p][h] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global average pooling
        for (int h = 0; h < H; h++) {
            float s = 0.0f;
            for (int p = 0; p < d; p++) s += conv_out[p][h];
            pool[h] = s / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float s = lin_b[c];
            for (int h = 0; h < H; h++) s += pool[h] * lin_W[h * C + c];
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