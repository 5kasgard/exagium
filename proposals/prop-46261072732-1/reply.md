```hypothesis
Family: label-tinycnn. A tiny 2D CNN (4 filters, 3x3, padding=1) with global average pooling and a linear head.
Why: The 8x8 digit images have strong local spatial structure; a small convolutional layer can capture stroke patterns that a linear model misses, while staying far cheaper than label-mlp16 (≈2300 mul/item vs 1184 for mlp16 but with better inductive bias).
Failure signal: dev accuracy ≤ 0.9613 (label-linear) would show the CNN's capacity or optimization is insufficient for this tiny dataset.
```

```python
"""label-tinycnn: tiny 2D CNN for 8x8 ordinal pixels.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Architecture: per-pixel z-score → Conv2d(1,4,3,padding=1) → ReLU → GlobalAvgPool → Linear(4,10).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  magic=0x434E4E01, d=64, H=4, C=10
  mean[64] float32, std[64] float32
  conv_w[4][1][3][3] float32 (36), conv_b[4] float32
  fc_w[10][4] float32 (40), fc_b[10] float32
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS, KERNEL, PAD = 4, 3, 1
IN_H, IN_W, IN_C = 8, 8, 1
OUT_H, OUT_W = IN_H, IN_W  # padding=1, stride=1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw, pad):
    """x: (N, C, H, W) -> (N, C*kh*kw, H_out*W_out)"""
    N, C, H, W = x.shape
    H_out = H + 2*pad - kh + 1
    W_out = W + 2*pad - kw + 1
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    col = np.zeros((N, C, kh, kw, H_out, W_out), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            col[:, :, i, j, :, :] = x_pad[:, :, i:i+H_out, j:j+W_out]
    return col.transpose(0, 1, 2, 3, 4, 5).reshape(N, C*kh*kw, H_out*W_out)

def col2im(col, x_shape, kh, kw, pad):
    N, C, H, W = x_shape
    H_out = H + 2*pad - kh + 1
    W_out = W + 2*pad - kw + 1
    col = col.reshape(N, C, kh, kw, H_out, W_out).transpose(0, 1, 2, 3, 4, 5)
    x_pad = np.zeros((N, C, H+2*pad, W+2*pad), dtype=col.dtype)
    for i in range(kh):
        for j in range(kw):
            x_pad[:, :, i:i+H_out, j:j+W_out] += col[:, :, i, j, :, :]
    return x_pad[:, :, pad:pad+H, pad:pad+W]

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 10

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-pixel z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd).reshape(n, 1, IN_H, IN_W)

    rng = np.random.default_rng(SEED)
    # init
    fan_in = IN_C * KERNEL * KERNEL
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, IN_C, KERNEL, KERNEL)) *
              math.sqrt(6.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fc_w = (rng.uniform(-1, 1, (C, NUM_FILTERS)) *
            math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (N,1,8,8)
        col = im2col(x, KERNEL, KERNEL, PAD)          # (N, 9, 64)
        conv_out = col.transpose(0, 2, 1) @ conv_w.reshape(IN_C*KERNEL*KERNEL, NUM_FILTERS).T  # (N, 64, 4)
        conv_out += conv_b
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.mean(axis=1)              # (N, 4)
        logits = pool_out @ fc_w.T + fc_b             # (N, 10)
        return logits, pool_out, relu_out, col

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad, probs

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pool_out, relu_out, col = forward(xb)
            loss, dlogits, _ = softmax_cross_entropy(logits, yb)

            # fc grads
            dfc_w = dlogits.T @ pool_out + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)

            # pool grad
            dpool = dlogits @ fc_w                    # (B, 4)
            drelu = dpool[:, None, :] / (OUT_H*OUT_W) # (B, 1, 4) -> broadcast to (B, 64, 4)
            drelu = np.broadcast_to(drelu, relu_out.shape)
            drelu[relu_out <= 0] = 0

            # conv grads
            dconv_w = col.transpose(0, 2, 1).reshape(-1, IN_C*KERNEL*KERNEL).T @ drelu.reshape(-1, NUM_FILTERS)
            dconv_w = dconv_w.T.reshape(NUM_FILTERS, IN_C, KERNEL, KERNEL) + L2 * conv_w
            dconv_b = drelu.sum(axis=(0,1))

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    magic = 0x434E4E01
    out = struct.pack("<4i", magic, d, NUM_FILTERS, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 row-major). Output record: 1 byte class.
 * Weights format (see train.py): magic, d, H, C, mean[64], std[64],
 * conv_w[H][1][3][3], conv_b[H], fc_w[C][H], fc_b[C]. All float32 LE.
 */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E01) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 4 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + 64*2*4 + (4*1*3*3 + 4 + 10*4 + 10)*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *mean = ptr; ptr += 64;
    const float *std  = ptr; ptr += 64;
    const float *conv_w = ptr; ptr += 4*1*3*3;
    const float *conv_b = ptr; ptr += 4;
    const float *fc_w   = ptr; ptr += 10*4;
    const float *fc_b   = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64], conv_out[64*4], pool_out[4], logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize
        for (int p = 0; p < 64; p++)
            in_f[p] = (xi[p] - mean[p]) / std[p];

        // conv: 4 filters, 3x3, pad=1, stride=1 -> 8x8 per filter
        // im2col manually: for each output position (oh,ow), 3x3 window
        for (int f = 0; f < 4; f++) {
            for (int oh = 0; oh < 8; oh++) {
                for (int ow = 0; ow < 8; ow++) {
                    float sum = conv_b[f];
                    for (int kh = 0; kh < 3; kh++) {
                        int ih = oh + kh - 1;
                        for (int kw = 0; kw < 3; kw++) {
                            int iw = ow + kw - 1;
                            if (ih >= 0 && ih < 8 && iw >= 0 && iw < 8) {
                                float val = in_f[ih*8 + iw];
                                sum += val * conv_w[f*9 + kh*3 + kw];
                            }
                        }
                    }
                    conv_out[(f*8 + oh)*8 + ow] = sum > 0 ? sum : 0; // ReLU
                }
            }
        }

        // global average pool over 8x8 for each filter
        for (int f = 0; f < 4; f++) {
            float sum = 0;
            for (int p = 0; p < 64; p++) sum += conv_out[f*64 + p];
            pool_out[f] = sum / 64.0f;
        }

        // linear
        for (int c = 0; c < 10; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < 4; f++) sum += pool_out[f] * fc_w[c*4 + f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < 10; c++)
            if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```