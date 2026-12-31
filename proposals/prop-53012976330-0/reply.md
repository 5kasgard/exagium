```hypothesis
Propose label-cnn: a tiny CNN (3x3 conv, 16 channels, ReLU, global average pooling, linear) exploiting 8x8 spatial structure. Weight sharing and pooling should capture stroke features better than per-pixel linear models, matching label-mlp16 accuracy (~0.977) at lower inference cost (~5k Ir/item vs 8.7k). If dev accuracy < 0.97 or Ir/item > 10k, the hypothesis fails.
```

```python
"""label-cnn: tiny CNN for 8x8 optdigits. python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only. Exports float32 weights: magic 0x434E4E31, d=64, H=16, C=10;
mean[64], std[64], conv_w[H][3][3], conv_b[H], fc_w[C][H], fc_b[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kh, kw):  # x: (n, h, w) -> (n, h-kh+1, w-kw+1, kh*kw)
    n, h, w = x.shape
    oh, ow = h - kh + 1, w - kw + 1
    cols = np.empty((n, oh, ow, kh * kw), dtype=np.float32)
    for i in range(oh):
        for j in range(ow):
            cols[:, i, j, :] = x[:, i:i + kh, j:j + kw].reshape(n, kh * kw)
    return cols


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 64
    rng = np.random.default_rng(SEED)

    # per-pixel normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std
    Ximg = Xn.reshape(n, 8, 8)  # (n, 8, 8)

    # im2col once
    cols = im2col(Ximg, 3, 3)  # (n, 6, 6, 9)
    cols_flat = cols.reshape(-1, 9)  # (n*36, 9)

    # init
    fan_in = 9
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (H, 9))).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / (H + C)), (C, H))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_col = cols_flat[idx.repeat(36)]  # (b*36, 9)
            yy = y[idx]

            # forward
            conv_out = x_col @ conv_w.T + conv_b  # (b*36, H)
            conv_out = conv_out.reshape(len(idx), 36, H)
            relu_out = np.maximum(conv_out, 0)
            gap = relu_out.mean(axis=1)  # (b, H)
            logits = gap @ fc_w.T + fc_b  # (b, C)

            # softmax cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            dlogits = probs / len(yy)  # (b, C)

            # backward
            dfc_w = dlogits.T @ gap + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dgap = dlogits @ fc_w  # (b, H)
            drelu = np.repeat(dgap[:, None, :], 36, axis=1) / 36.0  # (b, 36, H)
            drelu[relu_out == 0] = 0.0
            dconv_out = drelu.reshape(-1, H)  # (b*36, H)
            dconv_w = dconv_out.T @ x_col + L2 * conv_w
            dconv_b = dconv_out.sum(axis=0)

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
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
    out = struct.pack("<4i", magic, d, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * 3x3 conv, 16 ch, ReLU, global avg pool, linear. Input 64 bytes (8x8), output 1 byte class. */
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
    if (d != 64 || C != 10 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 64L*4*2 + H*9L*4 + H*4 + C*H*4L + C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + 64;
    const float *conv_w = std + 64;
    const float *conv_b = conv_w + H * 9;
    const float *fc_w = conv_b + H;
    const float *fc_b = fc_w + C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *img = malloc(64 * sizeof(float));
    float *conv_out = malloc(36 * H * sizeof(float));
    float *gap = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize
        for (int p = 0; p < 64; p++) img[p] = (xi[p] - mean[p]) / std[p];

        // conv 3x3, stride 1, no pad: 8x8 -> 6x6
        for (int c = 0; c < H; c++) {
            const float *kw = conv_w + c * 9;
            float b = conv_b[c];
            for (int iy = 0; iy < 6; iy++) {
                for (int ix = 0; ix < 6; ix++) {
                    float sum = b;
                    for (int ky = 0; ky < 3; ky++) {
                        for (int kx = 0; kx < 3; kx++) {
                            int py = iy + ky, px = ix + kx;
                            sum += img[py * 8 + px] * kw[ky * 3 + kx];
                        }
                    }
                    conv_out[(iy * 6 + ix) * H + c] = sum > 0 ? sum : 0; // ReLU
                }
            }
        }

        // global average pool
        for (int c = 0; c < H; c++) {
            float s = 0;
            for (int p = 0; p < 36; p++) s += conv_out[p * H + c];
            gap[c] = s / 36.0f;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            const float *fw = fc_w + c * H;
            for (int h = 0; h < H; h++) sum += gap[h] * fw[h];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```