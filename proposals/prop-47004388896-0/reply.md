```hypothesis
Family: label-cnn1 — a tiny CNN (one 3×3 conv layer with 8 filters, ReLU, global average pooling, linear 8→10).
Why: The 8×8 digit images have strong 2D spatial structure; a convolutional layer exploits translation invariance and local correlations better than a fully-connected linear model, while staying extremely small (≈300 parameters). This should surpass label-linear’s 96.1% accuracy at only modest CPU cost (a few thousand multiply-adds per item).
Failure signal: If dev accuracy ≤ 0.9613 or instructions/item exceeds label-gbdt’s ~42k, the family does not meet its goal.
```

```python
"""label-cnn1: tiny CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: input 1x8x8 → conv 8 filters 3x3 pad=1 → ReLU → global avg pool → linear 8→10.
Exported weights: magic 0x434E4E31, d=64, C=10; float32 arrays in order:
  mean[64], inv_std[64], conv_w[8][3][3], conv_b[8], lin_w[8][10], lin_b[10]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kh, kw, pad, stride):
    """x: (N, C, H, W) -> (N, C*kh*kw, OH, OW)"""
    N, C, H, W = x.shape
    OH = (H + 2 * pad - kh) // stride + 1
    OW = (W + 2 * pad - kw) // stride + 1
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant')
    col = np.zeros((N, C, kh, kw, OH, OW), dtype=x.dtype)
    for y in range(kh):
        y_max = y + stride * OH
        for x_ in range(kw):
            x_max = x_ + stride * OW
            col[:, :, y, x_, :, :] = x_pad[:, :, y:y_max:stride, x_:x_max:stride]
    return col.transpose(0, 1, 2, 3, 4, 5).reshape(N, C * kh * kw, OH, OW)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64 and C == 10

    rng = np.random.default_rng(SEED)

    # per-pixel normalization
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32).reshape(-1, 1, 8, 8)  # (N,1,8,8)

    # parameters
    # conv: 8 filters, 1 in-channel, 3x3
    conv_w = (rng.normal(0, math.sqrt(2.0 / 9), (8, 1, 3, 3))).astype(np.float32)
    conv_b = np.zeros(8, np.float32)
    # linear: 8 -> 10
    lin_w = (rng.normal(0, math.sqrt(2.0 / 8), (8, 10))).astype(np.float32)
    lin_b = np.zeros(10, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    t = 0

    for epoch in range(MAX_EPOCHS):
        if t >= max_steps:
            break
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            if t >= max_steps:
                break
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B,1,8,8)
            yy = y[idx]          # (B,)

            # forward
            # conv im2col
            col = im2col(x, 3, 3, 1, 1)                 # (B, 9, 8, 8)
            col = col.transpose(0, 2, 3, 1).reshape(-1, 9)  # (B*64, 9)
            conv_out = col @ conv_w.reshape(9, 8).T + conv_b  # (B*64, 8)
            conv_out = conv_out.reshape(BATCH, 8, 8, 8).transpose(0, 1, 2, 3)  # (B,8,8,8) -> (B,8,8,8)
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # global avg pool
            pool_out = relu_out.mean(axis=(2, 3))  # (B,8)
            # linear
            logits = pool_out @ lin_w + lin_b       # (B,10)

            # softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (B,10)

            # backward linear
            grad_lin_w = pool_out.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T  # (B,8)

            # backward pool (avg)
            grad_relu = np.repeat(np.repeat(grad_pool[:, :, None, None], 8, axis=2), 8, axis=3) / 64.0  # (B,8,8,8)

            # backward ReLU
            grad_conv = grad_relu * (conv_out > 0).astype(np.float32)  # (B,8,8,8)
            grad_conv = grad_conv.transpose(0, 2, 3, 1).reshape(-1, 8)  # (B*64,8)

            # backward conv (im2col)
            grad_conv_w = col.T @ grad_conv + L2 * conv_w.reshape(9, 8).T  # (9,8)
            grad_conv_w = grad_conv_w.T.reshape(8, 1, 3, 3)
            grad_conv_b = grad_conv.sum(axis=0)

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    inv_sd = (1.0 / sd).astype(np.float32)
    mu32 = mu.astype(np.float32)
    out = struct.pack("<3i", 0x434E4E31, d, C)
    out += mu32.tobytes() + inv_sd.tobytes()
    out += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (0..16). Output record: 1 byte class 0..9.
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=64, C=10
 *   float32 mean[64], inv_std[64]
 *   float32 conv_w[8][1][3][3] (72), conv_b[8]
 *   float32 lin_w[8][10] (80), lin_b[10] */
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
    if (nw < 12 || hd[0] != 0x434E4E31 || hd[1] != 64 || hd[2] != 10) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    int d = hd[1], C = hd[2];
    const float *p = (const float *)(hd + 3);
    const float *mean = p; p += 64;
    const float *inv_std = p; p += 64;
    const float *conv_w = p; p += 72;   // 8*1*3*3
    const float *conv_b = p; p += 8;
    const float *lin_w = p; p += 80;    // 8*10
    const float *lin_b = p; p += 10;
    if ((char *)p - (char *)hd != nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64];
    float conv_out[8][8][8];   // [c][h][w]
    float pool_out[8];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize
        for (int j = 0; j < 64; j++) {
            in_f[j] = (xi[j] - mean[j]) * inv_std[j];
        }

        // conv 3x3 pad=1 stride=1, 8 filters
        for (int c = 0; c < 8; c++) {
            const float *w = conv_w + c * 9;
            float b = conv_b[c];
            for (int h = 0; h < 8; h++) {
                for (int w_ = 0; w_ < 8; w_++) {
                    float acc = b;
                    for (int kh = 0; kh < 3; kh++) {
                        int ih = h + kh - 1;
                        if (ih < 0 || ih >= 8) continue;
                        for (int kw = 0; kw < 3; kw++) {
                            int iw = w_ + kw - 1;
                            if (iw < 0 || iw >= 8) continue;
                            acc += in_f[ih * 8 + iw] * w[kh * 3 + kw];
                        }
                    }
                    conv_out[c][h][w_] = acc > 0 ? acc : 0; // ReLU
                }
            }
        }

        // global average pool
        for (int c = 0; c < 8; c++) {
            float sum = 0;
            for (int h = 0; h < 8; h++)
                for (int w = 0; w < 8; w++)
                    sum += conv_out[c][h][w];
            pool_out[c] = sum / 64.0f;
        }

        // linear 8->10
        for (int c = 0; c < 10; c++) {
            float acc = lin_b[c];
            for (int u = 0; u < 8; u++)
                acc += pool_out[u] * lin_w[u * 10 + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < 10; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```