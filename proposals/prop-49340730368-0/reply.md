```hypothesis
Family: label-cnn (tiny 1-conv-layer CNN). The 8x8 pixel grid has clear 2D structure; a 3x3 convolution with 8 filters captures local strokes, then a linear layer classifies. This should beat label-linear (96.1%) by exploiting spatial locality, while staying fast (≈5k multiply-adds/item). If dev accuracy ≤96.5% or latency >2× label-linear, the CNN overhead isn't justified for this tiny dataset.
```

```python
"""label-cnn: tiny CNN for 8x8 optdigits.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Architecture: input 1x8x8 -> Conv2d(1,8,3x3,stride=1,pad=0) -> ReLU -> Flatten(8*6*6=288) -> Linear(288,10).
Weights file: magic(0x434E4E31), d=64, nf=8, fs=3, C=10; float32 mean[64], std[64], conv_W[8*1*3*3], conv_b[8], fc_W[288*10], fc_b[10]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 100
NF, FS = 8, 3          # conv filters, filter size
FC_IN = NF * (8 - FS + 1) ** 2   # 8*6*6 = 288

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw):       # x: (N,1,8,8) -> (N*36, 9)
    N = x.shape[0]
    H, W = 8, 8
    OH, OW = H - kh + 1, W - kw + 1
    cols = np.zeros((N, OH, OW, kh * kw), dtype=np.float32)
    for h in range(kh):
        for w in range(kw):
            cols[:, :, :, h * kw + w] = x[:, 0, h:h + OH, w:w + OW]
    return cols.reshape(-1, kh * kw)

def col2im(dcols, N, C, H, W, kh, kw):  # dcols: (N*OH*OW, kh*kw) -> (N,C,H,W)
    OH, OW = H - kh + 1, W - kw + 1
    dx = np.zeros((N, C, H, W), dtype=np.float32)
    dcols = dcols.reshape(N, OH, OW, kh * kw)
    for h in range(kh):
        for w in range(kw):
            dx[:, 0, h:h + OH, w:w + OW] += dcols[:, :, :, h * kw + w]
    return dx

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 64 and C == 10

    rng = np.random.default_rng(SEED)

    # per-pixel normalization
    mean = X.mean(axis=0).astype(np.float32)
    std  = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32).reshape(n, 1, 8, 8)

    # init weights
    conv_W = (rng.uniform(-1, 1, (NF, 1, FS, FS)) * math.sqrt(6.0 / (1 * FS * FS))).astype(np.float32)
    conv_b = np.zeros(NF, np.float32)
    fc_W   = (rng.uniform(-1, 1, (FC_IN, C)) * math.sqrt(6.0 / FC_IN)).astype(np.float32)
    fc_b   = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                 # (B,1,8,8)
            yy = y[idx]
            B = len(yy)

            # forward
            col = im2col(x, FS, FS)                 # (B*36, 9)
            conv_out = col @ conv_W.reshape(NF, -1).T + conv_b   # (B*36, NF)
            conv_out = conv_out.reshape(B, 6, 6, NF)
            relu_out = np.maximum(conv_out, 0)
            flat = relu_out.reshape(B, FC_IN)
            logits = flat @ fc_W + fc_b               # (B, C)

            # softmax cross-entropy gradient
            maxlog = logits.max(axis=1, keepdims=True)
            exp = np.exp(logits - maxlog)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B                       # (B, C)

            # backward fc
            dfc_W = flat.T @ dlogits + L2 * fc_W
            dfc_b = dlogits.sum(axis=0)
            dflat = dlogits @ fc_W.T                  # (B, FC_IN)

            # backward relu
            drelu = dflat.reshape(B, 6, 6, NF) * (conv_out > 0)

            # backward conv
            dcol = drelu.reshape(B * 36, NF) @ conv_W.reshape(NF, -1)   # (B*36, 9)
            dconv_W = drelu.reshape(B * 36, NF).T @ col + L2 * conv_W.reshape(NF, -1)
            dconv_b = drelu.sum(axis=(0,1,2))

            grads = [dconv_W.reshape(NF, 1, FS, FS), dconv_b, dfc_W, dfc_b]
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
    out = struct.pack("<5i", magic, d, NF, FS, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes()   # conv_W (NF,1,3,3)
    out += params[1].astype("<f4").tobytes()   # conv_b
    out += params[2].astype("<f4").tobytes()   # fc_W (288,10)
    out += params[3].astype("<f4").tobytes()   # fc_b
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels). Output: 1 byte class.
 * Weights layout (little-endian):
 *   int32 magic(0x434E4E31), d=64, nf=8, fs=3, C=10
 *   float32 mean[64], std[64]
 *   float32 conv_W[nf*1*fs*fs] (row-major: filter, channel, h, w)
 *   float32 conv_b[nf]
 *   float32 fc_W[288*10]       (row-major: 288 rows, 10 cols)
 *   float32 fc_b[10] */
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
    int d = hd[1], NF = hd[2], FS = hd[3], C = hd[4];
    if (d != 64 || NF != 8 || FS != 3 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int OH = 8 - FS + 1;           // 6
    int FC_IN = NF * OH * OH;      // 288
    long expected = 20 + 4L * (64 + 64 + NF * FS * FS + NF + FC_IN * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + 64;
    const float *conv_W = std + 64;
    const float *conv_b = conv_W + NF * FS * FS;
    const float *fc_W   = conv_b + NF;
    const float *fc_b   = fc_W + FC_IN * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64];
    float conv_out[8][6][6];
    float flat[288];
    float scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize
        for (int j = 0; j < 64; j++) in_f[j] = (xi[j] - mean[j]) / std[j];

        // conv + ReLU
        for (int f = 0; f < NF; f++) {
            const float *w = conv_W + f * FS * FS; // 9 weights
            for (int h = 0; h < OH; h++) {
                for (int w_ = 0; w_ < OH; w_++) {
                    float sum = conv_b[f];
                    for (int kh = 0; kh < FS; kh++) {
                        for (int kw = 0; kw < FS; kw++) {
                            int ih = h + kh, iw = w_ + kw;
                            sum += in_f[ih * 8 + iw] * w[kh * FS + kw];
                        }
                    }
                    conv_out[f][h][w_] = sum > 0.0f ? sum : 0.0f;
                }
            }
        }

        // flatten
        int idx = 0;
        for (int f = 0; f < NF; f++)
            for (int h = 0; h < OH; h++)
                for (int w = 0; w < OH; w++)
                    flat[idx++] = conv_out[f][h][w];

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int j = 0; j < FC_IN; j++) sum += flat[j] * fc_W[j * C + c];
            scores[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```