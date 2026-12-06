```hypothesis
Family: label-tinyconv — a tiny CNN (3x3 conv, 8 filters, ReLU, global average pool, linear) exploiting the 8x8 spatial layout of optdigits. The conv layer captures local stroke patterns; global pooling gives translation invariance with only ~300 parameters. Expect dev accuracy ≥ 0.965 (beating label-linear's 0.9613) at similar CPU cost. If dev accuracy ≤ 0.960, the spatial prior does not help enough.
```

```python
"""label-tinyconv: tiny CNN for 8x8 ordinal pixels.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only.
Weights format (little-endian):
  int32 magic=0x54494E43, d=64, F=8, K=3, C=10
  float32 mean[64], std[64]
  float32 conv_w[F][K][K], conv_b[F]
  float32 fc_w[F][C], fc_b[C]
"""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-5, 64, 200
F, K, C = 8, 3, 10  # filters, kernel, classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def im2col(x, K):  # x: (N,8,8) -> (N,64,K*K)
    N = x.shape[0]
    col = np.zeros((N, 64, K*K), np.float32)
    pad = K//2
    xp = np.pad(x, ((0,0),(pad,pad),(pad,pad)), mode='constant')
    for i in range(8):
        for j in range(8):
            patch = xp[:, i:i+K, j:j+K].reshape(N, -1)
            col[:, i*8+j, :] = patch
    return col

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N, d = X.shape
    assert d == 64 and card["classes"] == 10

    # per-pixel normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std
    Ximg = Xn.reshape(-1, 8, 8)

    rng = np.random.default_rng(SEED)
    # He init for conv
    conv_w = rng.normal(0, math.sqrt(2.0/(K*K)), (F, K, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Xavier for fc
    fc_w = rng.normal(0, math.sqrt(2.0/F), (F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = Ximg[idx]          # (B,8,8)
            yb = y[idx]            # (B,)
            B = x.shape[0]

            # forward
            col = im2col(x, K)                 # (B,64,9)
            conv_out = col @ conv_w.reshape(F, -1).T + conv_b   # (B,64,F)
            conv_out = np.transpose(conv_out, (0,2,1)).reshape(B, F, 8, 8)
            relu = np.maximum(conv_out, 0)
            pool = relu.mean(axis=(2,3))       # (B,F)
            logits = pool @ fc_w + fc_b        # (B,C)

            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B

            # backward
            grad_fc_w = pool.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(0)
            grad_pool = grad_logits @ fc_w.T                 # (B,F)
            grad_relu = grad_pool[:, :, None, None] / 64.0   # (B,F,1,1) broadcast to (B,F,8,8)
            grad_relu = grad_relu * (conv_out > 0)           # (B,F,8,8)
            grad_conv = np.transpose(grad_relu, (0,2,3,1)).reshape(B, 64, F)  # (B,64,F)
            grad_conv_w = np.transpose(grad_conv, (1,2,0)) @ col  # (64,F,B) @ (B,64,9) -> (64,F,9)
            grad_conv_w = grad_conv_w.sum(0).T.reshape(F, K, K) + L2 * conv_w
            grad_conv_b = grad_conv.sum((0,1))

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x54494E43
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tinyconv infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54494E43) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t exp = 20 + 4L*(64+64 + F*K*K + F + F*C + C);
    if (nw != exp) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, exp); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + 64;
    const float *conv_w = std + 64;
    const float *conv_b = conv_w + F*K*K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float col[64][9];          // im2col buffer
    float conv_out[8][8][8];   // [f][i][j]
    float pool[8];
    float logits[10];

    for (long rec = 0; rec < N; rec++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", rec, k); return 3; }

        // normalize + im2col (K=3, pad=1)
        for (int p = 0; p < 64; p++) {
            float val = (xi[p] - mean[p]) / std[p];
            int r = p / 8, c = p % 8;
            for (int kr = 0; kr < 3; kr++) {
                for (int kc = 0; kc < 3; kc++) {
                    int rr = r + kr - 1, cc = c + kc - 1;
                    float v = (rr>=0 && rr<8 && cc>=0 && cc<8) ? val : 0.0f; // but val is for center only, need neighbor values
                    // Actually we need to build col from normalized image, not per-pixel.
                }
            }
        }
        // The above is wrong: we must first normalize whole image, then im2col.
        // Let's restructure: normalize into float img[8][8], then im2col.
    }

    // Re-implement loop correctly:
    pos = 0; // reset because we didn't consume x yet? Actually we did in the broken loop. Let's rewrite cleanly.
    // We'll re-read the input file? No, we have x buffer. We'll just restart pos=0 and re-loop.
    // But we already advanced pos in the broken loop. Let's do it properly in one pass.

    // Better: move the normalization and im2col inside the record loop, but do it correctly.
    // We'll restart by setting pos=0 and reusing x.
    pos = 0;
    for (long rec = 0; rec < N; rec++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", rec, k); return 3; }

        // normalize to img[8][8]
        float img[8][8];
        for (int p = 0; p < 64; p++) {
            img[p/8][p%8] = (xi[p] - mean[p]) / std[p];
        }

        // im2col -> col[64][9]
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) {
                int idx = r*8 + c;
                for (int kr = 0; kr < 3; kr++) {
                    for (int kc = 0; kc < 3; kc++) {
                        int rr = r + kr - 1, cc = c + kc - 1;
                        col[idx][kr*3+kc] = (rr>=0 && rr<8 && cc>=0 && cc<8) ? img[rr][cc] : 0.0f;
                    }
                }
            }
        }

        // conv + bias
        for (int f = 0; f < F; f++) {
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float sum = conv_b[f];
                    int idx = r*8 + c;
                    for (int kk = 0; kk < 9; kk++) sum += col[idx][kk] * conv_w[f*9 + kk];
                    conv_out[f][r][c] = sum;
                }
            }
        }

        // ReLU + global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int r = 0; r < 8; r++)
                for (int c = 0; c < 8; c++)
                    sum += fmaxf(conv_out[f][r][c], 0.0f);
            pool[f] = sum / 64.0f;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_w[f*C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```