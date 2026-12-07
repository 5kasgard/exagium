```hypothesis
A tiny CNN (two 3x3 conv layers, 4 and 8 filters, global average pooling, linear) captures local stroke structure in 8x8 digits better than a linear bag-of-pixels model. It should exceed label-linear's 0.9613 dev accuracy while keeping inference cost under 10k Ir/item. If dev accuracy < 0.965 or cost > 15k Ir/item, the family fails its goals.
```

```python
"""label-smallcnn: two-layer CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: 8x8x1 -> Conv3x3(4) -> ReLU -> Conv3x3(8) -> ReLU -> GAP -> Linear(10).
Hyperparameters chosen on last 20% of train (validation), then retrained on all train.
Weight file: magic 0x434E4E31, d,H1,H2,C; float32 conv1_w[H1,9], conv1_b[H1], conv2_w[H2,H1,9], conv2_b[H2], fc_w[C,H2], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
MOMENTUM = 0.9
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5
H1, H2 = 4, 8  # conv filters


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kh, kw, pad, stride):
    """x: (N, C, H, W) -> (N, OH, OW, C*kh*kw)"""
    N, C, H, W = x.shape
    OH = (H + 2 * pad - kh) // stride + 1
    OW = (W + 2 * pad - kw) // stride + 1
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    cols = np.lib.stride_tricks.as_strided(
        xp,
        shape=(N, C, kh, kw, OH, OW),
        strides=(xp.strides[0], xp.strides[1], xp.strides[2], xp.strides[3],
                 xp.strides[2] * stride, xp.strides[3] * stride),
        writeable=False)
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N, OH, OW, -1)


def conv_forward(x, w, b, pad=1, stride=1):
    """x: (N, C, H, W), w: (OC, IC, KH, KW), b: (OC,) -> (N, OC, OH, OW)"""
    N, IC, H, W = x.shape
    OC, _, KH, KW = w.shape
    OH = (H + 2 * pad - KH) // stride + 1
    OW = (W + 2 * pad - KW) // stride + 1
    cols = im2col(x, KH, KW, pad, stride)  # (N, OH, OW, IC*KH*KW)
    w_row = w.reshape(OC, -1).T  # (IC*KH*KW, OC)
    out = cols @ w_row + b  # (N, OH, OW, OC)
    return out.transpose(0, 3, 1, 2)


def conv_backward(dout, x, w, pad=1, stride=1):
    """dout: (N, OC, OH, OW), x: (N, IC, H, W), w: (OC, IC, KH, KW)
    Returns dx (N, IC, H, W), dw (OC, IC, KH, KW), db (OC,)"""
    N, IC, H, W = x.shape
    OC, _, KH, KW = w.shape
    OH, OW = dout.shape[2], dout.shape[3]
    dout_t = dout.transpose(0, 2, 3, 1)  # (N, OH, OW, OC)
    cols = im2col(x, KH, KW, pad, stride)  # (N, OH, OW, IC*KH*KW)
    w_row = w.reshape(OC, -1).T  # (IC*KH*KW, OC)

    db = dout_t.sum(axis=(0, 1, 2))
    dw = (cols.reshape(-1, IC * KH * KW).T @ dout_t.reshape(-1, OC)).T.reshape(OC, IC, KH, KW)
    dcols = dout_t @ w_row.T  # (N, OH, OW, IC*KH*KW)
    dcols = dcols.reshape(N, OH, OW, IC, KH, KW)

    dx = np.zeros((N, IC, H + 2 * pad, W + 2 * pad), dtype=x.dtype)
    for kh in range(KH):
        for kw in range(KW):
            h_start = kh
            h_end = h_start + OH * stride
            w_start = kw
            w_end = w_start + OW * stride
            dx[:, :, h_start:h_end:stride, w_start:w_end:stride] += dcols[:, :, :, :, kh, kw]
    if pad > 0:
        dx = dx[:, :, pad:-pad, pad:-pad]
    return dx, dw, db


def linear_forward(x, w, b):
    return x @ w.T + b


def linear_backward(dout, x, w):
    dx = dout @ w
    dw = dout.T @ x
    db = dout.sum(axis=0)
    return dx, dw, db


def relu_forward(x):
    return np.maximum(x, 0)


def relu_backward(dout, x):
    return dout * (x > 0)


def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    dlogits = probs
    dlogits[np.arange(N), y] -= 1
    dlogits /= N
    return loss, dlogits


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 10
    assert X.shape[1] == 64

    # Normalize to [-1, 1] (0..16 -> -1..1)
    X = (X.astype(np.float32) - 8.0) / 8.0
    X = X.reshape(-1, 1, 8, 8)

    # Split: last 20% for validation (tuning)
    n = X.shape[0]
    val_size = n // 5
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    rng = np.random.default_rng(SEED)

    # Initialize weights
    scale1 = math.sqrt(2.0 / (1 * 3 * 3))
    conv1_w = (rng.normal(0, scale1, (H1, 1, 3, 3))).astype(np.float32)
    conv1_b = np.zeros(H1, np.float32)
    scale2 = math.sqrt(2.0 / (H1 * 3 * 3))
    conv2_w = (rng.normal(0, scale2, (H2, H1, 3, 3))).astype(np.float32)
    conv2_b = np.zeros(H2, np.float32)
    scale3 = math.sqrt(2.0 / H2)
    fc_w = (rng.normal(0, scale3, (C, H2))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b]
    vel = [np.zeros_like(p) for p in params]

    def forward(x):
        a1 = conv_forward(x, conv1_w, conv1_b)
        h1 = relu_forward(a1)
        a2 = conv_forward(h1, conv2_w, conv2_b)
        h2 = relu_forward(a2)
        # global average pooling
        gap = h2.mean(axis=(2, 3))
        logits = linear_forward(gap, fc_w, fc_b)
        return logits, (x, a1, h1, a2, h2, gap)

    def backward(dlogits, cache):
        x, a1, h1, a2, h2, gap = cache
        # linear
        dgap, dfc_w, dfc_b = linear_backward(dlogits, gap, fc_w)
        # GAP
        N, OC, OH, OW = h2.shape
        dh2 = np.zeros_like(h2)
        for i in range(OH):
            for j in range(OW):
                dh2[:, :, i, j] = dgap / (OH * OW)
        # relu2
        da2 = relu_backward(dh2, a2)
        # conv2
        dh1, dconv2_w, dconv2_b = conv_backward(da2, h1, conv2_w)
        # relu1
        da1 = relu_backward(dh1, a1)
        # conv1
        dx, dconv1_w, dconv1_b = conv_backward(da1, x, conv1_w)
        return [dconv1_w, dconv1_b, dconv2_w, dconv2_b, dfc_w, dfc_b]

    best_val_acc = 0.0
    best_epoch = 0
    best_params = None
    train_n = train_X.shape[0]

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = train_X[idx], train_y[idx]
            logits, cache = forward(xb)
            loss, dlogits = softmax_cross_entropy(logits, yb)
            grads = backward(dlogits, cache)
            # SGD with momentum + L2
            for i, (p, g) in enumerate(zip(params, grads)):
                if i % 2 == 0:  # weights only
                    g += L2 * p
                vel[i] = MOMENTUM * vel[i] + LR * g
                p -= vel[i]

        # Validation
        val_logits = forward(val_X)[0]
        val_acc = accuracy(val_logits, val_y)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break

    # Retrain on full data for best_epoch epochs
    params = [np.zeros_like(p) for p in best_params]
    vel = [np.zeros_like(p) for p in params]
    # Re-initialize with same seed
    rng = np.random.default_rng(SEED)
    conv1_w = (rng.normal(0, scale1, (H1, 1, 3, 3))).astype(np.float32)
    conv1_b = np.zeros(H1, np.float32)
    conv2_w = (rng.normal(0, scale2, (H2, H1, 3, 3))).astype(np.float32)
    conv2_b = np.zeros(H2, np.float32)
    fc_w = (rng.normal(0, scale3, (C, H2))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b]
    vel = [np.zeros_like(p) for p in params]

    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = forward(xb)
            loss, dlogits = softmax_cross_entropy(logits, yb)
            grads = backward(dlogits, cache)
            for i, (p, g) in enumerate(zip(params, grads)):
                if i % 2 == 0:
                    g += L2 * p
                vel[i] = MOMENTUM * vel[i] + LR * g
                p -= vel[i]

    # Save weights
    conv1_w, conv1_b, conv2_w, conv2_b, fc_w, fc_b = params
    magic = 0x434E4E31  # 'CNN1'
    d = 64
    header = struct.pack("<5i", magic, d, H1, H2, C)
    # flatten in order: conv1_w (H1,9), conv1_b (H1), conv2_w (H2,H1,9), conv2_b (H2), fc_w (C,H2), fc_b (C)
    conv1_w_flat = conv1_w.reshape(H1, -1).astype("<f4")
    conv2_w_flat = conv2_w.reshape(H2, -1).astype("<f4")
    fc_w_flat = fc_w.astype("<f4")
    out = header
    out += conv1_w_flat.tobytes()
    out += conv1_b.astype("<f4").tobytes()
    out += conv2_w_flat.tobytes()
    out += conv2_b.astype("<f4").tobytes()
    out += fc_w_flat.tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-smallcnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8). Output: 1 byte class.
 * Weight format: magic 0x434E4E31, d,H1,H2,C; float32 conv1_w[H1,9], conv1_b[H1],
 *                conv2_w[H2,H1,9], conv2_b[H2], fc_w[C,H2], fc_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (d != 64 || H1 <= 0 || H2 <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected weight size: H1*9 + H1 + H2*H1*9 + H2 + C*H2 + C floats
    long exp_floats = (long)H1 * 9 + H1 + (long)H2 * H1 * 9 + H2 + (long)C * H2 + C;
    if (nw != 20 + 4 * exp_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv1_w = p; p += H1 * 9;
    const float *conv1_b = p; p += H1;
    const float *conv2_w = p; p += (long)H2 * H1 * 9;
    const float *conv2_b = p; p += H2;
    const float *fc_w = p; p += (long)C * H2;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_img = malloc(1 * 8 * 8 * sizeof(float));
    float *conv1_out = malloc(H1 * 8 * 8 * sizeof(float));
    float *conv2_out = malloc(H2 * 8 * 8 * sizeof(float));
    float *gap = malloc(H2 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize to [-1,1] and lay out as 1x8x8
        for (int idx = 0; idx < 64; idx++)
            in_img[idx] = (xi[idx] - 8.0f) / 8.0f;

        // Conv1: 3x3, pad=1, stride=1, 1->H1
        for (int c = 0; c < H1; c++) {
            const float *w = conv1_w + c * 9;
            float b = conv1_b[c];
            for (int y = 0; y < 8; y++) {
                for (int x_ = 0; x_ < 8; x_++) {
                    float sum = b;
                    for (int ky = 0; ky < 3; ky++) {
                        int iy = y + ky - 1;
                        if (iy < 0 || iy >= 8) continue;
                        for (int kx = 0; kx < 3; kx++) {
                            int ix = x_ + kx - 1;
                            if (ix < 0 || ix >= 8) continue;
                            sum += in_img[iy * 8 + ix] * w[ky * 3 + kx];
                        }
                    }
                    conv1_out[(c * 8 + y) * 8 + x_] = MAX(sum, 0.0f); // ReLU
                }
            }
        }

        // Conv2: 3x3, pad=1, stride=1, H1->H2
        for (int c = 0; c < H2; c++) {
            const float *w = conv2_w + c * H1 * 9;
            float b = conv2_b[c];
            for (int y = 0; y < 8; y++) {
                for (int x_ = 0; x_ < 8; x_++) {
                    float sum = b;
                    for (int ic = 0; ic < H1; ic++) {
                        const float *in_ch = conv1_out + ic * 64;
                        const float *wc = w + ic * 9;
                        for (int ky = 0; ky < 3; ky++) {
                            int iy = y + ky - 1;
                            if (iy < 0 || iy >= 8) continue;
                            for (int kx = 0; kx < 3; kx++) {
                                int ix = x_ + kx - 1;
                                if (ix < 0 || ix >= 8) continue;
                                sum += in_ch[iy * 8 + ix] * wc[ky * 3 + kx];
                            }
                        }
                    }
                    conv2_out[(c * 8 + y) * 8 + x_] = MAX(sum, 0.0f); // ReLU
                }
            }
        }

        // Global average pooling
        for (int c = 0; c < H2; c++) {
            float sum = 0.0f;
            const float *ch = conv2_out + c * 64;
            for (int idx = 0; idx < 64; idx++) sum += ch[idx];
            gap[c] = sum / 64.0f;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            const float *w = fc_w + c * H2;
            for (int h = 0; h < H2; h++) sum += gap[h] * w[h];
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