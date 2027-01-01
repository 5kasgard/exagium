```hypothesis
We propose a tiny convolutional neural network (CNN) with one convolutional layer (8 filters, 3x3, padding=1), ReLU, global average pooling, and a linear classifier. This architecture exploits the 2D spatial structure of the 8x8 digit images, which the linear and MLP models ignore. With only ~170 parameters, it is extremely fast at inference (similar to label-linear) while achieving higher accuracy by learning translation-invariant features. If it does not beat label-gbdt (0.9791) on dev, or if its inference cost exceeds 40k instructions/item, the approach fails.
```

```python
"""Tiny CNN for 8x8 optdigits: conv(8,3x3,pad=1) -> ReLU -> global avg pool -> linear.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Tunes lr on last 20% of train, then trains on all.
Weights format: magic 0x434E4E31, d, H, C, k, pad, stride; then conv_w[H,9], conv_b[H], lin_w[H,C], lin_b[C] (all float32 LE)."""
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 100
L2 = 1e-4
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw, pad, stride):
    """x: (N, 1, H, W) -> (N*OH*OW, kh*kw)"""
    N, _, H, W = x.shape
    OH = (H + 2*pad - kh)//stride + 1
    OW = (W + 2*pad - kw)//stride + 1
    xp = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    # strides: (N, OH, OW, kh, kw) -> (N*OH*OW, kh*kw)
    s0, s1, s2, s3, s4 = xp.strides
    cols = np.lib.stride_tricks.as_strided(xp,
        shape=(N, OH, OW, kh, kw),
        strides=(s0, s1*stride, s2*stride, s3, s4))
    return cols.reshape(N*OH*OW, kh*kw)

def softmax_crossentropy_grad(logits, y):
    # logits: (N, C), y: (N,)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def train_model(X, y, H, lr, epochs, rng):
    N, d = X.shape
    assert d == 64
    X = X.astype(np.float32) / 16.0
    X = X.reshape(N, 1, 8, 8)
    C = 10
    kh = kw = 3
    pad = 1
    stride = 1
    OH = OW = 8  # with pad=1, stride=1, kernel=3

    # init
    conv_w = (rng.uniform(-1, 1, (H, kh*kw)) * math.sqrt(6.0 / (kh*kw))).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    lin_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    cols = im2col(X, kh, kw, pad, stride)  # (N*64, 9)
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x_cols = cols[idx*64:(idx+1)*64]  # (B*64, 9)
            yy = y[idx]

            # forward
            conv_out = x_cols @ conv_w.T + conv_b  # (B*64, H)
            np.maximum(conv_out, 0, out=conv_out)  # ReLU in-place
            pooled = conv_out.reshape(-1, 64, H).mean(axis=1)  # (B, H)
            logits = pooled @ lin_w + lin_b  # (B, C)

            # backward
            dlogits = softmax_crossentropy_grad(logits, yy).astype(np.float32)
            dlin_w = pooled.T @ dlogits + L2 * lin_w
            dlin_b = dlogits.sum(axis=0)
            dpooled = dlogits @ lin_w.T  # (B, H)
            dconv_out = np.repeat(dpooled[:, None, :], 64, axis=1).reshape(-1, H) / 64.0
            dconv_out[conv_out <= 0] = 0.0  # ReLU grad
            dconv_w = x_cols.T @ dconv_out + L2 * conv_w
            dconv_b = dconv_out.sum(axis=0)

            grads = [dconv_w, dconv_b, dlin_w, dlin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    rng = np.random.default_rng(SEED)
    n = len(X)
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # simple grid search on validation set
    best_acc = -1
    best_params = None
    best_H = 8
    best_lr = 3e-3
    for H in [4, 8, 16]:
        for lr in [1e-3, 3e-3, 1e-2]:
            params = train_model(X_tr, y_tr, H, lr, min(MAX_EPOCHS, math.ceil(SAMPLES / split)), rng)
            conv_w, conv_b, lin_w, lin_b = params
            # evaluate on val
            Xv = X_val.astype(np.float32) / 16.0
            Xv = Xv.reshape(-1, 1, 8, 8)
            cols = im2col(Xv, 3, 3, 1, 1)
            conv_out = cols @ conv_w.T + conv_b
            np.maximum(conv_out, 0, out=conv_out)
            pooled = conv_out.reshape(-1, 64, H).mean(axis=1)
            logits = pooled @ lin_w + lin_b
            pred = logits.argmax(axis=1)
            acc = (pred == y_val).mean()
            if acc > best_acc:
                best_acc = acc
                best_H = H
                best_lr = lr
                best_params = params

    # retrain on all data with best hyperparameters
    final_params = train_model(X, y, best_H, best_lr, min(MAX_EPOCHS, math.ceil(SAMPLES / n)), rng)
    conv_w, conv_b, lin_w, lin_b = final_params

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    kh = kw = 3
    pad = 1
    stride = 1
    header = struct.pack("<7i", magic, d, best_H, C, kh, pad, stride)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Tiny CNN inference for 8x8 optdigits: conv(8,3x3,pad=1) -> ReLU -> global avg pool -> linear.
 * ./infer weights.bin in.rec N
 * Each input record: 64 bytes (8x8). Output: one byte class (0-9). */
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
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], kh = hd[4], pad = hd[5], stride = hd[6];
    if (d != 64 || C != 10 || kh != 3 || pad != 1 || stride != 1 || H <= 0 || H > 64) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 28 + 4L * (H * 9 + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 7);
    const float *conv_b = conv_w + H * 9;
    const float *lin_w = conv_b + H;
    const float *lin_b = lin_w + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(H * 64 * sizeof(float));
    float *pooled = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float [0,1]
        float inp[64];
        for (int p = 0; p < 64; p++) inp[p] = xi[p] / 16.0f;

        // convolution: 8x8 input, 3x3 kernel, pad=1, stride=1 -> 8x8 output per filter
        for (int h = 0; h < H; h++) {
            const float *w = conv_w + h * 9;
            float b = conv_b[h];
            for (int y = 0; y < 8; y++) {
                for (int x_ = 0; x_ < 8; x_++) {
                    float sum = b;
                    for (int ky = 0; ky < 3; ky++) {
                        int iy = y + ky - 1;
                        for (int kx = 0; kx < 3; kx++) {
                            int ix = x_ + kx - 1;
                            if (iy >= 0 && iy < 8 && ix >= 0 && ix < 8) {
                                sum += inp[iy * 8 + ix] * w[ky * 3 + kx];
                            }
                        }
                    }
                    conv_out[h * 64 + y * 8 + x_] = sum > 0 ? sum : 0; // ReLU
                }
            }
        }

        // global average pooling
        for (int h = 0; h < H; h++) {
            float sum = 0;
            for (int p = 0; p < 64; p++) sum += conv_out[h * 64 + p];
            pooled[h] = sum / 64.0f;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int h = 0; h < H; h++) sum += pooled[h] * lin_w[h * C + c];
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