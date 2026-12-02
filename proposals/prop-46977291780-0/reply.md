```hypothesis
Family: label-tinycnn. A tiny CNN (8 3x3 filters, ReLU, global average pooling, 10-way linear) exploits local spatial structure in 8x8 digits. It should beat label-linear (0.961) on accuracy with comparable or lower CPU cost (~3k FMAs/item vs label-linear's 640 adds but fewer memory lookups). Failure: dev accuracy ≤ 0.961 or Ir/item ≥ 6000.
```
```python
"""label-tinycnn: Tiny CNN for 8x8 digit classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-pixel z-score -> 8x3x3 conv (valid) -> ReLU -> GAP -> FC(10).
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.05
MOMENTUM = 0.9
L2 = 1e-4
BATCH = 64
EPOCHS = 60
FILTERS = 8
K = 3  # kernel size

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 64
    H, W = 8, 8
    assert d == H * W

    rng = np.random.default_rng(SEED)
    n = X_bytes.shape[0]

    # Per-pixel normalization (z-score on training set)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std  # (n, 64)
    X_img = X.reshape(n, 1, H, W)  # NCHW

    # He init for conv
    fan_in = K * K
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (FILTERS, 1, K, K))).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    # Xavier for FC
    fc_w = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    # Momentum buffers
    v_conv_w = np.zeros_like(conv_w)
    v_conv_b = np.zeros_like(conv_b)
    v_fc_w = np.zeros_like(fc_w)
    v_fc_b = np.zeros_like(fc_b)

    OH = OW = H - K + 1  # 6
    pool_size = OH * OW  # 36

    def forward(x):
        # x: (B, 1, 8, 8)
        B = x.shape[0]
        # Conv: im2col + GEMM (simple loops, B small)
        out = np.zeros((B, FILTERS, OH, OW), np.float32)
        for f in range(FILTERS):
            for i in range(OH):
                for j in range(OW):
                    patch = x[:, 0, i:i+K, j:j+K]  # (B, 3, 3)
                    out[:, f, i, j] = (patch * conv_w[f, 0]).sum(axis=(1,2)) + conv_b[f]
        # ReLU
        np.maximum(out, 0, out=out)
        # Global average pooling
        gap = out.mean(axis=(2,3))  # (B, FILTERS)
        # FC
        logits = gap @ fc_w + fc_b  # (B, C)
        return logits, out, gap

    def softmax_cross_entropy_grad(logits, y):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B  # (B, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_img[idx]
            yb = y[idx]
            B = len(idx)

            logits, conv_out, gap = forward(xb)
            grad_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # FC grads
            grad_fc_w = gap.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ fc_w.T  # (B, FILTERS)

            # GAP grads -> conv_out grads
            grad_conv_out = np.zeros_like(conv_out)
            for f in range(FILTERS):
                grad_conv_out[:, f, :, :] = grad_gap[:, f:f+1, None, None] / pool_size

            # ReLU grad
            grad_conv_out[conv_out <= 0] = 0

            # Conv grads
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(FILTERS):
                for i in range(OH):
                    for j in range(OW):
                        patch = xb[:, 0, i:i+K, j:j+K]  # (B, 3, 3)
                        g = grad_conv_out[:, f, i, j]  # (B,)
                        grad_conv_w[f, 0] += (patch * g[:, None, None]).sum(axis=0)
                        grad_conv_b[f] += g.sum()
            grad_conv_w += L2 * conv_w

            # Momentum update
            v_conv_w = MOMENTUM * v_conv_w + LR * grad_conv_w
            v_conv_b = MOMENTUM * v_conv_b + LR * grad_conv_b
            v_fc_w = MOMENTUM * v_fc_w + LR * grad_fc_w
            v_fc_b = MOMENTUM * v_fc_b + LR * grad_fc_b
            conv_w -= v_conv_w
            conv_b -= v_conv_b
            fc_w -= v_fc_w
            fc_b -= v_fc_b

    # Pack weights: magic, version, d, FILTERS, C, K, mean[64], std[64], conv_w[8,3,3], conv_b[8], fc_w[8,10], fc_b[10]
    magic = 0x434E4E54  # 'TNNC'
    version = 1
    header = struct.pack("<5i", magic, version, d, FILTERS, C)
    # K is fixed 3, but store for safety
    header += struct.pack("<i", K)
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    body += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    body += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Tiny CNN: per-pixel z-score -> 8x3x3 conv (valid) -> ReLU -> GAP -> FC(10) -> argmax.
 * Weights format: magic(0x434E4E54), ver, d, F, C, K, mean[d], std[d], conv_w[F][K][K], conv_b[F], fc_w[F][C], fc_b[C]. */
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
    if (nw < 24 || hd[0] != 0x434E4E54) { fprintf(stderr, "bad weights\n"); return 3; }
    int version = hd[1], d = hd[2], F = hd[3], C = hd[4], K = hd[5];
    if (d != 64 || F != 8 || C != 10 || K != 3) { fprintf(stderr, "bad dims\n"); return 3; }
    const float *ptr = (const float *)(hd + 6);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *conv_w = ptr; ptr += F * K * K;
    const float *conv_b = ptr; ptr += F;
    const float *fc_w = ptr; ptr += F * C;
    const float *fc_b = ptr; ptr += C;
    long expected = 24 + (long)(d*2 + F*K*K + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const int H = 8, W = 8;
    const int OH = H - K + 1, OW = W - K + 1; // 6, 6
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc(F * OH * OW * sizeof(float));
    float *gap = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];
        // Conv + ReLU
        for (int f = 0; f < F; f++) {
            for (int oy = 0; oy < OH; oy++) {
                for (int ox = 0; ox < OW; ox++) {
                    float sum = conv_b[f];
                    for (int ky = 0; ky < K; ky++) {
                        for (int kx = 0; kx < K; kx++) {
                            int iy = oy + ky, ix = ox + kx;
                            int idx = iy * W + ix;
                            sum += norm[idx] * conv_w[(f * K + ky) * K + kx];
                        }
                    }
                    conv_out[(f * OH + oy) * OW + ox] = sum > 0 ? sum : 0;
                }
            }
        }
        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int p = 0; p < OH * OW; p++) sum += conv_out[f * OH * OW + p];
            gap[f] = sum / (OH * OW);
        }
        // FC
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += gap[f] * fc_w[f * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```