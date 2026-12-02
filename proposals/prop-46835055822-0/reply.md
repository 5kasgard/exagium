```hypothesis
A tiny CNN (label-conv) with one 3x3 convolutional layer (8 filters), global average pooling, and a linear classifier will exploit the 2D structure of 8x8 digits. It should surpass label-linear (0.9613) by learning local stroke patterns while keeping inference cost low (~5000 Ir/item). If dev accuracy ≤ 0.965, the 2D inductive bias does not help enough.
```

```python
"""label-conv: tiny CNN for 8x8 digit images.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-pixel z-score -> 8x8x1 -> Conv2d(8, 3x3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(10).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=100. Deterministic (seed=1)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 100
COUT, K = 8, 3  # conv filters, kernel size
MAGIC = 0x434E4E31  # 'CNN1'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kh, kw, pad):
    """x: (N, C, H, W) -> (N, H*W, C*kh*kw) with zero padding."""
    N, C, H, W = x.shape
    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode='constant')
    H_out, W_out = H, W
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, (kh, kw), axis=(2, 3))
    # cols: (N, C, H, W, kh, kw)
    cols = cols.transpose(0, 2, 3, 1, 4, 5).reshape(N, H_out * W_out, C * kh * kw)
    return cols


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N, D = X_bytes.shape
    assert D == 64

    # per-pixel z-scoring (same as label-linear)
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = ((X_bytes - mean) / std).astype(np.float32).reshape(N, 1, 8, 8)

    rng = np.random.default_rng(SEED)
    # He init for conv
    fan_in = 1 * K * K
    W_conv = rng.normal(0, math.sqrt(2.0 / fan_in), (COUT, 1, K, K)).astype(np.float32)
    b_conv = np.zeros(COUT, np.float32)
    # Linear: input COUT, output C
    fan_in_lin = COUT
    W_lin = rng.normal(0, math.sqrt(2.0 / fan_in_lin), (C, COUT)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X[idx], y[idx]
            # forward
            col = im2col(x, K, K, 1)  # (B, 64, 9)
            conv_out = col @ W_conv.reshape(COUT, -1).T + b_conv  # (B, 64, COUT)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)  # (B, COUT)
            logits = pool_out @ W_lin.T + b_lin  # (B, C)
            # softmax + cross entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = probs / len(yy)  # (B, C)
            # backward
            grad_W_lin = grad_logits.T @ pool_out + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin  # (B, COUT)
            grad_relu = grad_pool[:, None, :] / 64.0  # (B, 1, COUT) broadcast to (B, 64, COUT)
            grad_relu = grad_relu * (relu_out > 0)
            grad_W_conv = col.transpose(0, 2, 1) @ grad_relu  # (B, 9, 64) @ (B, 64, COUT) -> (B, 9, COUT)
            grad_W_conv = grad_W_conv.sum(axis=0).T + L2 * W_conv.reshape(COUT, -1)
            grad_W_conv = grad_W_conv.reshape(COUT, 1, K, K)
            grad_b_conv = grad_relu.sum(axis=(0, 1))
            grad_col = grad_relu @ W_conv.reshape(COUT, -1)  # (B, 64, 9)
            # no need to backprop to input
            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, D, COUT, K, C
    hdr = struct.pack("<5i", MAGIC, D, COUT, K, C)
    body = (mean.tobytes() + std.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() + b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (8x8 pixels). Output: 1-byte class.
 * Weights format: magic(0x434E4E31), D, COUT, K, C; mean[D], std[D],
 *   W_conv[COUT][1][K][K], b_conv[COUT], W_lin[C][COUT], b_lin[C] (all float32 LE). */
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
    int D = hd[1], COUT = hd[2], K = hd[3], C = hd[4];
    if (D != 64 || K != 3 || COUT <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 20 + (size_t)D * 8 + (size_t)COUT * 1 * K * K * 4 + COUT * 4 + (size_t)C * COUT * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += D;
    const float *std  = ptr; ptr += D;
    const float *W_conv = ptr; ptr += COUT * 1 * K * K;
    const float *b_conv = ptr; ptr += COUT;
    const float *W_lin = ptr; ptr += C * COUT;
    const float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(D * sizeof(float));
    float *conv_out = malloc(64 * COUT * sizeof(float));  // 8x8=64 spatial positions
    float *pool_out = malloc(COUT * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        // normalize
        for (int j = 0; j < D; j++) norm[j] = (xi[j] - mean[j]) / std[j];
        // conv: 8x8x1 -> 8x8xCOUT, kernel 3x3 pad=1
        for (int c = 0; c < COUT; c++) {
            const float *wc = W_conv + c * 9;
            for (int py = 0; py < 8; py++) {
                for (int px = 0; px < 8; px++) {
                    float acc = b_conv[c];
                    for (int ky = 0; ky < 3; ky++) {
                        int y = py + ky - 1;
                        if (y < 0 || y >= 8) continue;
                        for (int kx = 0; kx < 3; kx++) {
                            int x_ = px + kx - 1;
                            if (x_ < 0 || x_ >= 8) continue;
                            acc += norm[y * 8 + x_] * wc[ky * 3 + kx];
                        }
                    }
                    conv_out[(py * 8 + px) * COUT + c] = acc > 0 ? acc : 0;  // ReLU
                }
            }
        }
        // global average pool over 64 spatial positions
        for (int c = 0; c < COUT; c++) {
            float sum = 0;
            for (int s = 0; s < 64; s++) sum += conv_out[s * COUT + c];
            pool_out[c] = sum / 64.0f;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            const float *wc = W_lin + c * COUT;
            for (int u = 0; u < COUT; u++) acc += pool_out[u] * wc[u];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```