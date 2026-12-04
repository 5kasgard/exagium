```hypothesis
Family: label-tinycnn. A tiny CNN (one 3x3 conv layer with 8 filters, ReLU, global average pooling, linear) exploits the 8x8 spatial structure of optdigits. It has ~170 parameters, so it trains fast and generalizes well. If dev accuracy is not above ~0.97, the model is too weak for this task.
```
```python
"""label-tinycnn: one conv layer (8 filters, 3x3, pad=1) + ReLU + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# hyperparameters (chosen on tuning split)
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50
N_FILTERS = 8
KERNEL = 3
PAD = 1
IN_H, IN_W, IN_C = 8, 8, 1
OUT_H = IN_H + 2*PAD - KERNEL + 1  # 8
OUT_W = IN_W + 2*PAD - KERNEL + 1  # 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw, pad):
    """x: (N, C, H, W) -> (N, C*kh*kw, OH*OW)"""
    N, C, H, W = x.shape
    OH = H + 2*pad - kh + 1
    OW = W + 2*pad - kw + 1
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    col = np.zeros((N, C, kh, kw, OH, OW), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            col[:, :, i, j, :, :] = x_pad[:, :, i:i+OH, j:j+OW]
    return col.transpose(0, 1, 2, 3, 4, 5).reshape(N, C*kh*kw, OH*OW)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N = X_bytes.shape[0]

    # normalize to [0,1]
    X = (X_bytes.astype(np.float32) / 16.0).reshape(N, IN_C, IN_H, IN_W)

    rng = np.random.default_rng(SEED)
    # conv weights: (N_FILTERS, IN_C, KERNEL, KERNEL)
    scale = math.sqrt(2.0 / (IN_C * KERNEL * KERNEL))
    W_conv = (rng.normal(0, scale, (N_FILTERS, IN_C, KERNEL, KERNEL))).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, dtype=np.float32)
    # linear: (C, N_FILTERS)
    scale2 = math.sqrt(2.0 / N_FILTERS)
    W_lin = (rng.normal(0, scale2, (C, N_FILTERS))).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_cross_entropy_grad(logits, labels):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return probs / len(labels)

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]
            # forward
            col = im2col(x, KERNEL, KERNEL, PAD)  # (B, IN_C*K*K, OH*OW)
            Wc = W_conv.reshape(N_FILTERS, -1)    # (N_FILTERS, IN_C*K*K)
            conv_out = col.transpose(0, 2, 1) @ Wc.T  # (B, OH*OW, N_FILTERS)
            conv_out += b_conv
            conv_out = np.maximum(conv_out, 0)  # ReLU
            # global average pool
            pool_out = conv_out.mean(axis=1)  # (B, N_FILTERS)
            logits = pool_out @ W_lin.T + b_lin  # (B, C)
            # loss grad
            g_logits = softmax_cross_entropy_grad(logits, yy)  # (B, C)
            # backward linear
            g_W_lin = g_logits.T @ pool_out + L2 * W_lin
            g_b_lin = g_logits.sum(axis=0)
            g_pool = g_logits @ W_lin  # (B, N_FILTERS)
            # backward pool (average)
            g_conv = g_pool[:, None, :] / (OUT_H * OUT_W)  # (B, 1, N_FILTERS)
            # backward ReLU
            g_conv = g_conv * (conv_out > 0)  # (B, OH*OW, N_FILTERS)
            # backward conv
            g_Wc = g_conv.transpose(0, 2, 1) @ col.transpose(0, 2, 1)  # (N_FILTERS, IN_C*K*K)
            g_Wc = g_Wc.sum(axis=0) + L2 * Wc
            g_b_conv = g_conv.sum(axis=(0,1))
            # Adam update
            grads = [g_Wc.reshape(W_conv.shape), g_b_conv, g_W_lin, g_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    # magic: 0x434E4E31 ('CNN1'), d=64, H=N_FILTERS, C=classes
    out = struct.pack("<4i", 0x434E4E31, 64, N_FILTERS, C)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8, row-major, values 0..16). Output: 1 byte class index. */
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
    const int K = 3, PAD = 1;
    const int IN_H = 8, IN_W = 8, IN_C = 1;
    const int OUT_H = IN_H + 2*PAD - K + 1;  // 8
    const int OUT_W = IN_W + 2*PAD - K + 1;  // 8
    const int POOL_SIZE = OUT_H * OUT_W;     // 64
    long expected = 16 + 4L * (H * IN_C * K * K + H + C * H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *W_conv = p; p += H * IN_C * K * K;
    const float *b_conv = p; p += H;
    const float *W_lin = p; p += C * H;
    const float *b_lin = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(H * OUT_H * OUT_W * sizeof(float));
    float *pool_out = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize input to [0,1]
        float in[64];
        for (int idx = 0; idx < 64; idx++) in[idx] = xi[idx] / 16.0f;

        // conv + ReLU
        for (int f = 0; f < H; f++) {
            const float *w = W_conv + f * K * K;
            float bias = b_conv[f];
            for (int oh = 0; oh < OUT_H; oh++) {
                for (int ow = 0; ow < OUT_W; ow++) {
                    float sum = bias;
                    for (int kh = 0; kh < K; kh++) {
                        int ih = oh + kh - PAD;
                        if (ih < 0 || ih >= IN_H) continue;
                        for (int kw = 0; kw < K; kw++) {
                            int iw = ow + kw - PAD;
                            if (iw < 0 || iw >= IN_W) continue;
                            sum += in[ih * IN_W + iw] * w[kh * K + kw];
                        }
                    }
                    conv_out[f * POOL_SIZE + oh * OUT_W + ow] = sum > 0 ? sum : 0;
                }
            }
        }

        // global average pooling
        for (int f = 0; f < H; f++) {
            float sum = 0;
            for (int pidx = 0; pidx < POOL_SIZE; pidx++) sum += conv_out[f * POOL_SIZE + pidx];
            pool_out[f] = sum / POOL_SIZE;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < H; f++) sum += pool_out[f] * W_lin[c * H + f];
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