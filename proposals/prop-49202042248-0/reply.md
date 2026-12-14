```hypothesis
The optdigits task has strong 2D spatial structure (8×8 pixels). A tiny CNN with one 3×3 convolutional layer (8 filters) + ReLU + fully-connected layer exploits local translation invariance and should outperform the linear baseline (0.9613) with moderate compute (~5.5k multiply-adds/item). If dev accuracy is below 0.965, the spatial inductive bias does not help enough for this resolution.
```
```python
"""CNN family for 8×8 ordinal pixel tasks: one 3×3 conv layer (8 filters) + ReLU + FC.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format: magic=0x434E4E31, d, F, K, C; then norm_table[d][256], conv_bias[F],
conv_weight[F][K][K], fc_bias[C], fc_weight[(d_sqrt-K+1)^2 * F][C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
F = 8          # number of filters
K = 3          # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
SEED = 1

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
    side = int(math.isqrt(d))
    assert side * side == d, "input must be square"
    out_side = side - K + 1
    flat_dim = out_side * out_side * F

    rng = np.random.default_rng(SEED)

    # Per-position normalization tables (for 0..255)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    norm_table = np.zeros((d, 256), dtype=np.float32)
    for pos in range(d):
        norm_table[pos] = (np.arange(256, dtype=np.float32) - mean[pos]) / std[pos]

    # Normalize training data
    X_norm = np.zeros((n, d), dtype=np.float32)
    for pos in range(d):
        X_norm[:, pos] = norm_table[pos, X[:, pos]]
    X_img = X_norm.reshape(n, side, side)  # (n, 8, 8)

    # Initialize weights
    # conv_weight: (F, K, K) He init
    fan_in = K * K
    conv_weight = (rng.normal(0, math.sqrt(2.0 / fan_in), (F, K, K))).astype(np.float32)
    conv_bias = np.zeros(F, dtype=np.float32)
    # fc_weight: (flat_dim, C) He init
    fc_weight = (rng.normal(0, math.sqrt(2.0 / flat_dim), (flat_dim, C))).astype(np.float32)
    fc_bias = np.zeros(C, dtype=np.float32)

    params = [conv_weight, conv_bias, fc_weight, fc_bias]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def softmax_cross_entropy_grad(logits, y_idx):
        # logits: (batch, C)
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)  # (batch, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X_img[idx]          # (b, 8, 8)
            y_batch = y[idx]              # (b,)
            b = len(idx)

            # Forward conv
            conv_out = np.zeros((b, F, out_side, out_side), dtype=np.float32)
            for f in range(F):
                for i in range(out_side):
                    for j in range(out_side):
                        patch = x_batch[:, i:i+K, j:j+K]  # (b, K, K)
                        conv_out[:, f, i, j] = conv_bias[f] + np.sum(patch * conv_weight[f], axis=(1, 2))
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            flat = relu_out.reshape(b, flat_dim)
            # FC
            logits = flat @ fc_weight + fc_bias
            # Loss gradient
            dlogits = softmax_cross_entropy_grad(logits, y_batch)  # (b, C)

            # Backward FC
            dfc_weight = flat.T @ dlogits + L2 * fc_weight
            dfc_bias = dlogits.sum(axis=0)
            dflat = dlogits @ fc_weight.T  # (b, flat_dim)
            # Backward ReLU
            drelu = dflat.reshape(b, F, out_side, out_side) * (relu_out > 0)
            # Backward conv
            dconv_weight = np.zeros_like(conv_weight)
            dconv_bias = np.zeros_like(conv_bias)
            for f in range(F):
                for i in range(out_side):
                    for j in range(out_side):
                        grad = drelu[:, f, i, j]  # (b,)
                        dconv_bias[f] += grad.sum()
                        patch = x_batch[:, i:i+K, j:j+K]  # (b, K, K)
                        for di in range(K):
                            for dj in range(K):
                                dconv_weight[f, di, dj] += np.sum(grad[:, None, None] * patch[:, di, dj])
            dconv_weight += L2 * conv_weight

            grads = [dconv_weight, dconv_bias, dfc_weight, dfc_bias]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # Header: magic, d, F, K, C
    header = struct.pack("<5i", 0x434E4E31, d, F, K, C)
    # norm_table (d*256 floats)
    body = norm_table.astype("<f4").tobytes()
    # conv_bias (F), conv_weight (F*K*K)
    body += conv_bias.astype("<f4").tobytes()
    body += conv_weight.astype("<f4").tobytes()
    # fc_bias (C), fc_weight (flat_dim*C)
    body += fc_bias.astype("<f4").tobytes()
    body += fc_weight.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* CNN family (one 3x3 conv + ReLU + FC) for 8x8 ordinal pixel tasks.
 * ./infer weights.bin in.rec N
 * Each input record: 64 bytes (pixels 0..16). Output: one byte class. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int side = (int)sqrt(d);
    if (side * side != d) { fprintf(stderr, "input not square\n"); return 3; }
    int out_side = side - K + 1;
    int flat_dim = out_side * out_side * F;

    long expected = 20L + 4L * ((long)d * 256 + F + (long)F * K * K + C + (long)flat_dim * C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *norm_table = ptr; ptr += d * 256;
    const float *conv_bias = ptr; ptr += F;
    const float *conv_weight = ptr; ptr += (long)F * K * K;
    const float *fc_bias = ptr; ptr += C;
    const float *fc_weight = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * out_side * out_side);
    float *flat = malloc(sizeof(float) * flat_dim);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize pixels via lookup table
        for (int p = 0; p < d; p++) norm[p] = norm_table[p * 256 + xi[p]];

        // Convolution + ReLU
        int idx = 0;
        for (int f = 0; f < F; f++) {
            for (int oy = 0; oy < out_side; oy++) {
                for (int ox = 0; ox < out_side; ox++) {
                    float sum = conv_bias[f];
                    for (int ky = 0; ky < K; ky++) {
                        for (int kx = 0; kx < K; kx++) {
                            int py = oy + ky, px = ox + kx;
                            int pos = py * side + px;
                            float w = conv_weight[((f * K + ky) * K + kx)];
                            sum += norm[pos] * w;
                        }
                    }
                    conv_out[idx++] = sum > 0.0f ? sum : 0.0f;
                }
            }
        }

        // Fully connected
        for (int c = 0; c < C; c++) scores[c] = fc_bias[c];
        for (int k = 0; k < flat_dim; k++) {
            float val = conv_out[k];
            for (int c = 0; c < C; c++) scores[c] += val * fc_weight[(long)k * C + c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```