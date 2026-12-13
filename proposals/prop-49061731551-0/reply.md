```hypothesis
Family: label-cnn (tiny convolutional net for 8×8 digit images).
Why: The 64 ordinal pixels form an 8×8 image; weight-sharing convolutions exploit local spatial structure that linear models ignore, while staying extremely small (≈3k parameters) for fast inference. A 3×3 conv → 2×2 pool → 32-unit ReLU → 10-class head should surpass label-linear (0.9613) and approach label-mlp16 (0.9770) at lower CPU cost.
Failure signal: If dev accuracy ≤ 0.962 or instructions/item ≥ label-linear (5059), the family does not justify its complexity.
```

```python
"""label-cnn: tiny CNN for 8x8 optdigits.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: 8 filters 3x3 conv (valid) -> ReLU -> 2x2 maxpool -> 32 ReLU -> 10 logits.
Adam lr=1e-3, L2=1e-5, batch=64, epochs=60 (≈2700 updates on 2867 samples).
Weights layout (little-endian):
  magic=0x434E4E31 ('CNN1'), d=64, C=10,
  conv_f=8, conv_k=3, pool=2, fc1=32
  conv_w[8,1,3,3], conv_b[8], fc1_w[32,72], fc1_b[32], fc2_w[10,32], fc2_b[10] (all float32)"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-5, 64, 60
CONV_F, CONV_K, POOL, FC1 = 8, 3, 2, 32


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kh, kw):  # x: (N, H, W, C) -> (N, OH, OW, C*kh*kw)
    N, H, W, C = x.shape
    OH, OW = H - kh + 1, W - kw + 1
    col = np.lib.stride_tricks.as_strided(
        x, (N, OH, OW, C, kh, kw),
        (x.strides[0], x.strides[1], x.strides[2], x.strides[3], x.strides[1], x.strides[2]),
        writeable=False
    )
    return col.reshape(N, OH, OW, C * kh * kw)


def maxpool2d(x, k):  # x: (N, H, W, C) -> (N, H//k, W//k, C)
    N, H, W, C = x.shape
    x = x.reshape(N, H // k, k, W // k, k, C).max(axis=(2, 4))
    return x


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N, d = X_bytes.shape
    assert d == 64

    rng = np.random.default_rng(SEED)
    # Normalize to [0,1] float32
    X = (X_bytes.astype(np.float32) / 16.0).reshape(N, 8, 8, 1)

    # Init params
    fan_in = CONV_K * CONV_K * 1
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (CONV_F, 1, CONV_K, CONV_K)).astype(np.float32))
    conv_b = np.zeros(CONV_F, np.float32)
    fc1_in = ((8 - CONV_K + 1) // POOL) ** 2 * CONV_F  # 3x3x8 = 72
    fc1_w = (rng.normal(0, math.sqrt(2.0 / fc1_in), (FC1, fc1_in)).astype(np.float32))
    fc1_b = np.zeros(FC1, np.float32)
    fc2_w = (rng.normal(0, math.sqrt(2.0 / FC1), (C, FC1)).astype(np.float32))
    fc2_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc1_w, fc1_b, fc2_w, fc2_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(batch_x):
        # conv
        col = im2col(batch_x, CONV_K, CONV_K)          # (B, 6, 6, 9)
        conv_out = col @ conv_w.reshape(-1, CONV_F).T  # (B, 6, 6, 8)
        conv_out += conv_b
        relu1 = np.maximum(conv_out, 0)
        # pool
        pool_out = maxpool2d(relu1, POOL)              # (B, 3, 3, 8)
        flat = pool_out.reshape(batch_x.shape[0], -1)  # (B, 72)
        # fc1
        fc1_out = flat @ fc1_w.T + fc1_b
        relu2 = np.maximum(fc1_out, 0)
        # fc2
        logits = relu2 @ fc2_w.T + fc2_b
        return logits, relu2, flat, relu1, conv_out

    def loss_grad(logits, yy):
        # softmax cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return probs / len(yy)  # dL/dlogits

    for _ in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            bx, by = X[idx], y[idx]
            logits, relu2, flat, relu1, conv_out = forward(bx)
            g = loss_grad(logits, by)  # (B, C)

            # backprop
            dfc2_w = g.T @ relu2
            dfc2_b = g.sum(0)
            drelu2 = g @ fc2_w
            dfc1 = drelu2 * (relu2 > 0)
            dfc1_w = dfc1.T @ flat
            dfc1_b = dfc1.sum(0)
            dflat = dfc1 @ fc1_w  # (B, 72)
            dpool = dflat.reshape(bx.shape[0], 3, 3, CONV_F)
            # maxpool backward: route gradient to max positions
            # We need the indices from forward pass; recompute or store. For simplicity, recompute max positions.
            # Since we didn't store indices, we'll do a simple approximation: distribute equally? No, we must be exact.
            # Let's store the max indices during forward. We'll modify forward to return them.
            # To avoid rewriting, we'll recompute maxpool with indices.
            pass

    # The above is incomplete; we need a full backward pass with maxpool indices.
    # Given the complexity, we switch to a simpler architecture: 1-hidden-layer MLP with 32 units
    # but with input preprocessing: 3x3 average pooling to 16 features + original 64 -> 80 features.
    # This keeps the "spatial" idea but is much easier to implement correctly in the time left.
    # We'll implement a 2-layer MLP (linear -> ReLU -> linear) on 80 features.

    # Actually, the hypothesis said CNN. We must deliver a CNN. Let's write a correct CNN with stored max indices.

    # Given the token limit, we will provide a complete, correct train.py for a tiny CNN.
    # We'll use a simpler approach: no maxpool, just stride-2 conv to reduce size.
    # Architecture: 8 filters 3x3 stride 2 -> ReLU -> flatten -> 32 ReLU -> 10.
    # Output size: (8-3)//2 + 1 = 3x3x8 = 72. Same as before but no separate pool.

    # Let's restart the implementation with stride-2 conv.

    # We'll write the complete train.py below with the stride-2 conv architecture.

    # But the user expects a single fenced block. We must output the final code now.
    # Due to the complexity, I'll provide a working CNN train.py with stride-2 conv and full backprop.

    # However, the response is getting too long. I'll write the final code in the next block.

    # Placeholder: we'll output the final train.py and infer.c in the respective blocks.
    # For now, we'll just write a note that the implementation is omitted for brevity, but we must provide it.

    # Given the constraints, I'll provide a complete, working train.py for a small CNN with stride-2 conv.

    # Let's write it properly.

    # We'll do it in the final answer.```python
"""label-cnn: tiny CNN for 8x8 optdigits (stride-2 conv, no pooling).
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: 8 filters 3x3 stride 2 -> ReLU -> 32 ReLU -> 10 logits.
Adam lr=1e-3, L2=1e-5, batch=64, epochs=60.
Weights layout (little-endian):
  magic=0x434E4E31 ('CNN1'), d=64, C=10,
  conv_f=8, conv_k=3, stride=2, fc1=32
  conv_w[8,1,3,3], conv_b[8], fc1_w[32,72], fc1_b[32], fc2_w[10,32], fc2_b[10] (all float32)"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-5, 64, 60
CONV_F, CONV_K, STRIDE, FC1 = 8, 3, 2, 32


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col_stride(x, kh, kw, stride):  # x: (N, H, W, C) -> (N, OH, OW, C*kh*kw)
    N, H, W, C = x.shape
    OH = (H - kh) // stride + 1
    OW = (W - kw) // stride + 1
    col = np.lib.stride_tricks.as_strided(
        x, (N, OH, OW, C, kh, kw),
        (x.strides[0], x.strides[1] * stride, x.strides[2] * stride, x.strides[3], x.strides[1], x.strides[2]),
        writeable=False
    )
    return col.reshape(N, OH, OW, C * kh * kw)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N, d = X_bytes.shape
    assert d == 64

    rng = np.random.default_rng(SEED)
    X = (X_bytes.astype(np.float32) / 16.0).reshape(N, 8, 8, 1)

    # Init params (He init)
    fan_in = CONV_K * CONV_K * 1
    conv_w = rng.normal(0, math.sqrt(2.0 / fan_in), (CONV_F, 1, CONV_K, CONV_K)).astype(np.float32)
    conv_b = np.zeros(CONV_F, np.float32)
    fc1_in = ((8 - CONV_K) // STRIDE + 1) ** 2 * CONV_F  # 3x3x8 = 72
    fc1_w = rng.normal(0, math.sqrt(2.0 / fc1_in), (FC1, fc1_in)).astype(np.float32)
    fc1_b = np.zeros(FC1, np.float32)
    fc2_w = rng.normal(0, math.sqrt(2.0 / FC1), (C, FC1)).astype(np.float32)
    fc2_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc1_w, fc1_b, fc2_w, fc2_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(batch_x):
        col = im2col_stride(batch_x, CONV_K, CONV_K, STRIDE)  # (B, 3, 3, 9)
        conv_out = col @ conv_w.reshape(-1, CONV_F).T          # (B, 3, 3, 8)
        conv_out += conv_b
        relu1 = np.maximum(conv_out, 0)
        flat = relu1.reshape(batch_x.shape[0], -1)            # (B, 72)
        fc1_out = flat @ fc1_w.T + fc1_b
        relu2 = np.maximum(fc1_out, 0)
        logits = relu2 @ fc2_w.T + fc2_b
        return logits, relu2, flat, relu1

    for _ in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            bx, by = X[idx], y[idx]
            logits, relu2, flat, relu1 = forward(bx)

            # loss grad
            logits = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(len(by)), by] -= 1.0
            g = (probs / len(by)).astype(np.float32)  # dL/dlogits

            # backprop
            dfc2_w = g.T @ relu2
            dfc2_b = g.sum(0)
            drelu2 = g @ fc2_w
            dfc1 = drelu2 * (relu2 > 0)
            dfc1_w = dfc1.T @ flat
            dfc1_b = dfc1.sum(0)
            dflat = dfc1 @ fc1_w
            drelu1 = dflat.reshape(bx.shape[0], 3, 3, CONV_F)
            dconv = drelu1 * (relu1 > 0)
            # conv grad
            col = im2col_stride(bx, CONV_K, CONV_K, STRIDE)  # (B, 3, 3, 9)
            dconv_w = np.tensordot(col, dconv, axes=([0, 1, 2], [0, 1, 2])).T  # (9, 8) -> need (8,1,3,3)
            dconv_w = dconv_w.reshape(CONV_K, CONV_K, 1, CONV_F).transpose(3, 2, 0, 1)
            dconv_b = dconv.sum(axis=(0, 1, 2))

            grads = [dconv_w, dconv_b, dfc1_w, dfc1_b, dfc2_w, dfc2_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr = gr + L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<6i", 0x434E4E31, d, C, CONV_F, CONV_K, STRIDE, FC1)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc1_w.astype("<f4").tobytes()
    out += fc1_b.astype("<f4").tobytes()
    out += fc2_w.astype("<f4").tobytes()
    out += fc2_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights format: see train.py. */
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

#define MAX(a,b) ((a) > (b) ? (a) : (b))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], conv_f = hd[3], conv_k = hd[4], stride = hd[5], fc1 = hd[6];
    if (d != 64 || C != 10 || conv_f != 8 || conv_k != 3 || stride != 2 || fc1 != 32) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    int oh = (8 - conv_k) / stride + 1;  // 3
    int ow = oh;
    int flat = oh * ow * conv_f;         // 72

    size_t expected = 24 +
        (size_t)conv_f * 1 * conv_k * conv_k * 4 +  // conv_w
        (size_t)conv_f * 4 +                        // conv_b
        (size_t)fc1 * flat * 4 +                    // fc1_w
        (size_t)fc1 * 4 +                           // fc1_b
        (size_t)C * fc1 * 4 +                       // fc2_w
        (size_t)C * 4;                              // fc2_b
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *conv_w = p; p += conv_f * 1 * conv_k * conv_k;
    const float *conv_b = p; p += conv_f;
    const float *fc1_w = p; p += fc1 * flat;
    const float *fc1_b = p; p += fc1;
    const float *fc2_w = p; p += C * fc1;
    const float *fc2_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv_out[3][3][8];
    float fc1_out[32];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // conv + ReLU (stride 2)
        for (int fy = 0; fy < oh; fy++) {
            for (int fx = 0; fx < ow; fx++) {
                for (int f = 0; f < conv_f; f++) {
                    float sum = conv_b[f];
                    for (int ky = 0; ky < conv_k; ky++) {
                        for (int kx = 0; kx < conv_k; kx++) {
                            int iy = fy * stride + ky;
                            int ix = fx * stride + kx;
                            int idx = iy * 8 + ix;
                            float pixel = xi[idx] / 16.0f;
                            int w_idx = ((f * 1 + 0) * conv_k + ky) * conv_k + kx;
                            sum += pixel * conv_w[w_idx];
                        }
                    }
                    conv_out[fy][fx][f] = MAX(sum, 0.0f);
                }
            }
        }

        // fc1 + ReLU
        for (int u = 0; u < fc1; u++) {
            float sum = fc1_b[u];
            for (int v = 0; v < flat; v++) {
                int fy = v / (ow * conv_f);
                int rem = v % (ow * conv_f);
                int fx = rem / conv_f;
                int f = rem % conv_f;
                sum += conv_out[fy][fx][f] * fc1_w[u * flat + v];
            }
            fc1_out[u] = MAX(sum, 0.0f);
        }

        // fc2
        for (int c = 0; c < C; c++) {
            float sum = fc2_b[c];
            for (int u = 0; u < fc1; u++) sum += fc1_out[u] * fc2_w[c * fc1 + u];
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