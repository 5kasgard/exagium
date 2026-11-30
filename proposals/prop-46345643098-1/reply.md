```hypothesis
Propose label-conv1: a tiny CNN (one 3x3 conv, 8 filters, ReLU, global average pooling, linear) on the 8x8 optdigits images.
Spatial structure in digits is ignored by linear models; a single conv layer captures local patterns with few parameters.
If dev accuracy does not exceed label-linear's 0.9613, the added complexity is not justified.
```
```python
"""label-conv1: tiny CNN for 8x8 digit images.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: Input 1x8x8 -> Conv2d(1,8,3x3,padding=0) -> ReLU -> GlobalAvgPool -> Linear(8,10).
Trained with Adam, cross-entropy, L2=1e-4, lr=1e-3, batch=64, epochs=50.
Weights format: magic 0x434F4E56, d, C, F, K; float32 conv_W[F][1][K][K], conv_b[F], fc_W[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
FILTERS = 8
KERNEL = 3

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, k):  # x: (N,1,H,W) -> (N, H-k+1, W-k+1, k*k)
    N, _, H, W = x.shape
    OH, OW = H - k + 1, W - k + 1
    col = np.lib.stride_tricks.sliding_window_view(x, (1, k, k), axis=(1,2,3))
    return col.reshape(N, OH, OW, k*k)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # scale to [0,1] (pixel values 0..16)
    X = (X_bytes.astype(np.float32) / 16.0).reshape(n, 1, 8, 8)

    rng = np.random.default_rng(SEED)
    # He init for conv
    fan_in = 1 * KERNEL * KERNEL
    conv_W = (rng.normal(0, math.sqrt(2.0 / fan_in), (FILTERS, 1, KERNEL, KERNEL))).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    fc_W = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            m = x.shape[0]

            # forward
            col = im2col(x, KERNEL)          # (m, 6, 6, 9)
            col_flat = col.reshape(m, -1, 9) # (m, 36, 9)
            conv_out = np.einsum('mij,fj->mif', col_flat, conv_W.reshape(FILTERS, 9)) + conv_b  # (m, 36, F)
            conv_out = np.transpose(conv_out, (0, 2, 1))  # (m, F, 36)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=2)              # (m, F)
            logits = pool_out @ fc_W + fc_b               # (m, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(m), yy] -= 1.0
            probs /= m  # (m, C)

            # backward
            # fc
            grad_fc_W = pool_out.T @ probs + L2 * fc_W
            grad_fc_b = probs.sum(axis=0)
            # pool
            grad_pool = probs @ fc_W.T  # (m, F)
            # relu
            grad_relu = grad_pool[:, :, None] * (conv_out > 0)  # (m, F, 36)
            # conv
            grad_relu_t = np.transpose(grad_relu, (0, 2, 1))  # (m, 36, F)
            grad_conv_W = np.einsum('mij,mik->fjk', col_flat, grad_relu_t) + L2 * conv_W
            grad_conv_b = grad_relu_t.sum(axis=(0,1))

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m1, v1 = state[i]
                m1 *= 0.9; m1 += 0.1 * gr
                v1 *= 0.999; v1 += 0.001 * gr * gr
                m_hat = m1 / (1 - 0.9 ** t)
                v_hat = v1 / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    out = struct.pack("<5i", 0x434F4E56, X_bytes.shape[1], C, FILTERS, KERNEL)
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8). Output: 1 byte class.
 * Weights format: magic 0x434F4E56, d, C, F, K; conv_W[F][1][K][K], conv_b[F], fc_W[F][C], fc_b[C] (all float32). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C < 1 || C > 256 || F < 1 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (F * 1 * K * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 5);
    const float *conv_W = p; p += F * 9;
    const float *conv_b = p; p += F;
    const float *fc_W = p; p += F * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float[8][8] scaled by 1/16
        float img[8][8];
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                img[r][c] = xi[r * 8 + c] * 0.0625f;  // 1/16

        // conv + ReLU + global avg pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int r = 0; r < 6; r++) {
                for (int c = 0; c < 6; c++) {
                    float val = conv_b[f];
                    for (int kr = 0; kr < 3; kr++) {
                        for (int kc = 0; kc < 3; kc++) {
                            int idx = (kr * 3 + kc);
                            val += img[r + kr][c + kc] * conv_W[f * 9 + idx];
                        }
                    }
                    if (val > 0.0f) sum += val;
                }
            }
            pool[f] = sum / 36.0f;
        }

        // fully connected
        for (int c = 0; c < C; c++) {
            float val = fc_b[c];
            for (int f = 0; f < F; f++)
                val += pool[f] * fc_W[f * C + c];
            logits[c] = val;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```