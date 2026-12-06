```hypothesis
Family: label-cnn8 (tiny 2D CNN: 8 filters 3×3, ReLU, global average pooling, linear 10-way).
Why: 8×8 digits have strong local spatial structure; 3×3 filters capture strokes, global pooling gives translation invariance, only ~170 parameters so inference is extremely fast and overfitting is minimal on 2867 train samples.
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 8685 (label-mlp16).
```

```python
"""label-cnn8: tiny 2D CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input 8x8 -> Conv2d(8, 3x3, stride=1, pad=0) -> ReLU -> GlobalAvgPool -> Linear(8->10).
Deterministic (seed=1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
C_IN, H_IN, W_IN = 1, 8, 8
K_H, K_W = 3, 3
C_OUT = 8
CLASSES = 10
H_OUT = H_IN - K_H + 1  # 6
W_OUT = W_IN - K_W + 1  # 6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, k_h, k_w):
    """x: (N, 1, 8, 8) -> (N*6*6, 9)"""
    N = x.shape[0]
    out_h, out_w = H_IN - k_h + 1, W_IN - k_w + 1
    col = np.zeros((N, k_h * k_w, out_h * out_w), dtype=np.float32)
    for i in range(k_h):
        for j in range(k_w):
            patch = x[:, 0, i:i + out_h, j:j + out_w].reshape(N, -1)
            col[:, i * k_w + j, :] = patch
    return col.transpose(0, 2, 1).reshape(-1, k_h * k_w)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 10
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize pixels to [0,1] float32, shape (N,1,8,8)
    X = (X.astype(np.float32) / 16.0).reshape(n, 1, 8, 8)

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    fan_in = K_H * K_W * C_IN
    W_conv = (rng.normal(0, math.sqrt(2.0 / fan_in), (C_OUT, K_H, K_W)).astype(np.float32))
    b_conv = np.zeros(C_OUT, dtype=np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / C_OUT), (C_OUT, CLASSES)).astype(np.float32))
    b_fc = np.zeros(CLASSES, dtype=np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (B,1,8,8)
        col = im2col(x, K_H, K_W)            # (B*36, 9)
        conv_out = col @ W_conv.reshape(C_OUT, -1).T + b_conv  # (B*36, 8)
        conv_out = conv_out.reshape(x.shape[0], H_OUT * W_OUT, C_OUT)  # (B,36,8)
        relu_out = np.maximum(conv_out, 0)
        gap = relu_out.mean(axis=1)          # (B,8)
        logits = gap @ W_fc + b_fc           # (B,10)
        return logits, gap, relu_out, conv_out, col

    def softmax_grad(logits, y_idx):
        # logits: (B,10), y_idx: (B,)
        m = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - m)
        p = e / e.sum(axis=1, keepdims=True)
        p[np.arange(len(y_idx)), y_idx] -= 1.0
        return p / len(y_idx)  # (B,10)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, gap, relu_out, conv_out, col = forward(xb)
            g_logits = softmax_grad(logits, yb)  # (B,10)

            # FC grads
            g_W_fc = gap.T @ g_logits + L2 * W_fc
            g_b_fc = g_logits.sum(axis=0)

            # GAP grads
            g_gap = g_logits @ W_fc.T  # (B,8)

            # ReLU grads
            g_relu = np.zeros_like(relu_out)
            g_relu[:, :, :] = g_gap[:, None, :] / (H_OUT * W_OUT)
            g_relu[conv_out <= 0] = 0.0

            # Conv grads
            g_conv = g_relu.reshape(-1, C_OUT)  # (B*36, 8)
            g_W_conv = col.T @ g_conv  # (9, 8)
            g_W_conv = g_W_conv.T.reshape(C_OUT, K_H, K_W) + L2 * W_conv
            g_b_conv = g_conv.sum(axis=0)

            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, dims, then flat arrays
    # Magic: 0x434E4E38 ('CNN8')
    # Dims: C_IN, H_IN, W_IN, C_OUT, K_H, K_W, CLASSES (7 ints)
    hdr = struct.pack("<8i", 0x434E4E38, C_IN, H_IN, W_IN, C_OUT, K_H, K_W, CLASSES)
    blob = hdr
    blob += W_conv.astype("<f4").tobytes()
    blob += b_conv.astype("<f4").tobytes()
    blob += W_fc.astype("<f4").tobytes()
    blob += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn8 infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights format: magic 0x434E4E38, 7 int32 dims, then float32 arrays:
 *   W_conv[C_OUT][K_H][K_W], b_conv[C_OUT], W_fc[C_OUT][CLASSES], b_fc[CLASSES] */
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
    if (nw < 32 || hd[0] != 0x434E4E38) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int C_IN = hd[1], H_IN = hd[2], W_IN = hd[3], C_OUT = hd[4], K_H = hd[5], K_W = hd[6], CLASSES = hd[7];
    if (C_IN != 1 || H_IN != 8 || W_IN != 8 || C_OUT != 8 || K_H != 3 || K_W != 3 || CLASSES != 10) {
        fprintf(stderr, "bad dims\n"); return 3; }
    const int H_OUT = H_IN - K_H + 1;  // 6
    const int W_OUT = W_IN - K_W + 1;  // 6
    const int GAP_SIZE = H_OUT * W_OUT; // 36
    const int CONV_W_SIZE = C_OUT * K_H * K_W; // 72
    const int FC_W_SIZE = C_OUT * CLASSES;     // 80
    const long expected = 32L + 4L * (CONV_W_SIZE + C_OUT + FC_W_SIZE + CLASSES);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W_conv = (const float *)(hd + 8);
    const float *b_conv = W_conv + CONV_W_SIZE;
    const float *W_fc = b_conv + C_OUT;
    const float *b_fc = W_fc + FC_W_SIZE;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *col = malloc(sizeof(float) * GAP_SIZE * CONV_W_SIZE); // max 36*9=324
    float *conv_out = malloc(sizeof(float) * GAP_SIZE * C_OUT);   // 36*8=288
    float *gap = malloc(sizeof(float) * C_OUT);                   // 8
    float *logits = malloc(sizeof(float) * CLASSES);              // 10

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // im2col: xi[64] -> col[36][9]
        int col_idx = 0;
        for (int oh = 0; oh < H_OUT; oh++) {
            for (int ow = 0; ow < W_OUT; ow++) {
                for (int kh = 0; kh < K_H; kh++) {
                    for (int kw = 0; kw < K_W; kw++) {
                        int ih = oh + kh, iw = ow + kw;
                        col[col_idx++] = xi[ih * 8 + iw] / 16.0f;
                    }
                }
            }
        }

        // Conv: col[36,9] @ W_conv[8,9]^T + b_conv -> conv_out[36,8]
        for (int p = 0; p < GAP_SIZE; p++) {
            for (int c = 0; c < C_OUT; c++) {
                float sum = b_conv[c];
                const float *w = W_conv + c * CONV_W_SIZE / C_OUT; // 9
                const float *cp = col + p * (K_H * K_W);
                for (int kk = 0; kk < K_H * K_W; kk++) sum += cp[kk] * w[kk];
                conv_out[p * C_OUT + c] = sum;
            }
        }

        // ReLU + GlobalAvgPool -> gap[8]
        for (int c = 0; c < C_OUT; c++) {
            float sum = 0.0f;
            for (int p = 0; p < GAP_SIZE; p++) {
                float v = conv_out[p * C_OUT + c];
                sum += v > 0.0f ? v : 0.0f;
            }
            gap[c] = sum / GAP_SIZE;
        }

        // FC: gap[8] @ W_fc[8,10] + b_fc -> logits[10]
        for (int cl = 0; cl < CLASSES; cl++) {
            float sum = b_fc[cl];
            for (int c = 0; c < C_OUT; c++) sum += gap[c] * W_fc[c * CLASSES + cl];
            logits[cl] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int cl = 1; cl < CLASSES; cl++)
            if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```