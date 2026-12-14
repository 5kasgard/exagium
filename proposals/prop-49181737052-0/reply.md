```hypothesis
A tiny 1-layer CNN (3×3 conv, 16 filters, ReLU, global average pooling, linear) exploits the 2D spatial structure of 8×8 digits. It should beat label-linear's 96.1% accuracy with comparable per-item cost (~5k multiply-adds). Failure if dev accuracy ≤96.5% or inference cost >2× label-linear.
```

```python
"""Tiny 1-layer CNN for 8x8 digit images: 3x3 conv (16 filters), ReLU, global avg pool, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CONV_F = 16          # number of 3x3 filters
CONV_K = 3           # kernel size
POOL = "avg"         # global average pooling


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
    C = card["classes"]
    n, d = X.shape
    assert d == 64, "expect 8x8=64 pixels"

    # Normalize pixels to [0,1] (input is 0..16)
    X = X.astype(np.float32) / 16.0

    rng = np.random.default_rng(SEED)

    # He init for conv weights (fan_in = 3*3=9)
    scale = math.sqrt(2.0 / 9.0)
    W_conv = (rng.normal(0, scale, (CONV_F, CONV_K, CONV_K)).astype(np.float32))
    b_conv = np.zeros(CONV_F, np.float32)

    # Xavier init for FC (fan_in = CONV_F after pooling)
    scale2 = math.sqrt(6.0 / (CONV_F + C))
    W_fc = (rng.uniform(-scale2, scale2, (CONV_F, C)).astype(np.float32))
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute conv indices for speed: for each output position (6x6), list of (filter, ky, kx, input_idx)
    # But we'll just use loops for clarity; n is small (2867)
    OH = OW = 8 - CONV_K + 1  # 6
    num_pos = OH * OW  # 36

    def forward_batch(xb):
        """xb: (B, 64) -> returns (B, C) logits, and cache for backward"""
        B = xb.shape[0]
        x_img = xb.reshape(B, 8, 8)          # (B,8,8)
        # Conv: (B,8,8) * (F,3,3) -> (B,F,6,6)
        conv_out = np.zeros((B, CONV_F, OH, OW), np.float32)
        for f in range(CONV_F):
            for ky in range(CONV_K):
                for kx in range(CONV_K):
                    conv_out[:, f, :, :] += x_img[:, ky:ky+OH, kx:kx+OW] * W_conv[f, ky, kx]
        conv_out += b_conv.reshape(1, CONV_F, 1, 1)
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global average pool -> (B, F)
        pooled = relu_out.mean(axis=(2, 3))
        # FC
        logits = pooled @ W_fc + b_fc
        cache = (xb, x_img, conv_out, relu_out, pooled)
        return logits, cache

    def softmax_grad(logits, yy):
        """Return dL/dlogits for cross-entropy, shape (B,C)"""
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yy] -= 1.0
        return (probs / B).astype(np.float32)

    def backward_batch(cache, dlogits):
        """Compute gradients for all params. cache from forward_batch."""
        xb, x_img, conv_out, relu_out, pooled = cache
        B = xb.shape[0]

        # FC gradients
        dW_fc = pooled.T @ dlogits + L2 * W_fc
        db_fc = dlogits.sum(axis=0)

        # Pooling gradient: dpooled = dlogits @ W_fc.T -> (B,F)
        dpooled = dlogits @ W_fc.T

        # Global avg pool gradient: each of 36 positions gets dpooled / 36
        drelu = np.zeros_like(relu_out)
        for f in range(CONV_F):
            drelu[:, f, :, :] = dpooled[:, f].reshape(B, 1, 1) / num_pos

        # ReLU gradient
        dconv = drelu * (conv_out > 0)

        # Conv gradients
        dW_conv = np.zeros_like(W_conv)
        db_conv = np.zeros_like(b_conv)
        for f in range(CONV_F):
            for ky in range(CONV_K):
                for kx in range(CONV_K):
                    # dW_conv[f,ky,kx] = sum_{b,oy,ox} x_img[b, oy+ky, ox+kx] * dconv[b,f,oy,ox]
                    patch = x_img[:, ky:ky+OH, kx:kx+OW]  # (B,6,6)
                    dW_conv[f, ky, kx] = (patch * dconv[:, f, :, :]).sum() + L2 * W_conv[f, ky, kx]
            db_conv[f] = dconv[:, f, :, :].sum()

        return [dW_conv, db_conv, dW_fc, db_fc]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = forward_batch(xb)
            dlogits = softmax_grad(logits, yb)
            grads = backward_batch(cache, dlogits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, CONV_F, CONV_K, C
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, CONV_F, CONV_K, C)
    # Order: W_conv (F,K,K), b_conv (F), W_fc (F,C), b_fc (C)
    body = (W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Tiny 1-layer CNN inference: 3x3 conv (16 filters), ReLU, global avg pool, linear.
 * ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8, 0..16). Output: 1 byte class 0..9. */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 16 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int OH = 8 - K + 1;  // 6
    int OW = OH;
    int num_pos = OH * OW;  // 36

    // Expected weight size: header(20) + F*K*K*4 + F*4 + F*C*4 + C*4
    long expect = 20 + 4L * (F * K * K + F + F * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expect); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W_conv = p; p += F * K * K;
    const float *b_conv = p; p += F;
    const float *W_fc = p; p += F * C;
    const float *b_fc = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float conv_out[16][6][6];
    float pooled[16];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize input to [0,1] (divide by 16)
        float img[8][8];
        for (int yy = 0; yy < 8; yy++)
            for (int xx = 0; xx < 8; xx++)
                img[yy][xx] = xi[yy * 8 + xx] * (1.0f / 16.0f);

        // Conv + bias
        for (int f = 0; f < F; f++) {
            for (int oy = 0; oy < OH; oy++) {
                for (int ox = 0; ox < OW; ox++) {
                    float sum = b_conv[f];
                    for (int ky = 0; ky < K; ky++) {
                        for (int kx = 0; kx < K; kx++) {
                            float w = W_conv[((f * K + ky) * K + kx)];
                            sum += img[oy + ky][ox + kx] * w;
                        }
                    }
                    conv_out[f][oy][ox] = sum;
                }
            }
        }

        // ReLU + global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int oy = 0; oy < OH; oy++)
                for (int ox = 0; ox < OW; ox++) {
                    float v = conv_out[f][oy][ox];
                    sum += (v > 0.0f ? v : 0.0f);
                }
            pooled[f] = sum / num_pos;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++)
                sum += pooled[f] * W_fc[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```