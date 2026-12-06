```hypothesis
Family: label-cnn (small convolutional network). The 8x8 pixel grid of optdigits has local spatial structure (strokes) that convolution exploits with weight sharing. One 3x3 conv layer (8/16/32/64 filters, tuned on last 20% of train), ReLU, global average pooling, and a linear head. Per-pixel z-score normalization matches label-linear preprocessing. Expects to beat label-linear (0.9613) and approach label-mlp16 (0.9770) with far fewer multiply-adds per item. If dev accuracy < 0.965, the hypothesis fails.
```
```python
"""label-cnn: one conv layer + ReLU + global avg pool + linear for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter search space (tuned on last 20% of train)
FILTER_CHOICES = [8, 16, 32, 64]
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
KERNEL = 3
PAD = 1
STRIDE = 1
IN_H, IN_W = 8, 8
IN_CH = 1
OUT_CH = 10  # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, k, pad, stride):
    """x: (N, H, W, C) -> (N, H_out, W_out, k*k*C)"""
    N, H, W, C = x.shape
    H_out = (H + 2*pad - k) // stride + 1
    W_out = (W + 2*pad - k) // stride + 1
    x_pad = np.pad(x, ((0,0), (pad,pad), (pad,pad), (0,0)), mode='constant')
    col = np.zeros((N, H_out, W_out, k*k*C), dtype=np.float32)
    for i in range(k):
        for j in range(k):
            col[:, :, :, i*k*C + j*C : i*k*C + (j+1)*C] = x_pad[:, i*stride:i*stride+H_out, j*stride:j*stride+W_out, :]
    return col.reshape(N, H_out, W_out, k, k, C)

def conv_forward(x, W, b):
    """x: (N, H, W, C), W: (F, k, k, C), b: (F,) -> (N, H, W, F)"""
    N, H, W, C = x.shape
    F, k, _, _ = W.shape
    H_out = (H + 2*PAD - k) // STRIDE + 1
    W_out = (W + 2*PAD - k) // STRIDE + 1
    col = im2col(x, k, PAD, STRIDE)  # (N, H_out, W_out, k*k*C)
    W_row = W.reshape(F, -1).T       # (k*k*C, F)
    out = col @ W_row + b            # (N, H_out, W_out, F)
    return out

def conv_backward(dout, x, W):
    """dout: (N, H_out, W_out, F), x: (N, H, W, C), W: (F, k, k, C)
       returns dx (N, H, W, C), dW (F, k, k, C), db (F,)"""
    N, H, W, C = x.shape
    F, k, _, _ = W.shape
    H_out = (H + 2*PAD - k) // STRIDE + 1
    W_out = (W + 2*PAD - k) // STRIDE + 1
    col = im2col(x, k, PAD, STRIDE)  # (N, H_out, W_out, k*k*C)
    # dW: (k*k*C, F) = col^T @ dout
    dW = col.transpose(0,1,2,3).reshape(-1, k*k*C).T @ dout.reshape(-1, F)
    dW = dW.T.reshape(F, k, k, C)
    db = dout.reshape(-1, F).sum(axis=0)
    # dx: col_grad = dout @ W_row^T
    W_row = W.reshape(F, -1)         # (F, k*k*C)
    dcol = dout.reshape(-1, F) @ W_row.T  # (N*H_out*W_out, k*k*C)
    dcol = dcol.reshape(N, H_out, W_out, k, k, C)
    dx = np.zeros((N, H + 2*PAD, W + 2*PAD, C), dtype=np.float32)
    for i in range(k):
        for j in range(k):
            dx[:, i*STRIDE:i*STRIDE+H_out, j*STRIDE:j*STRIDE+W_out, :] += dcol[:, :, :, i, j, :]
    dx = dx[:, PAD:PAD+H, PAD:PAD+W, :]
    return dx, dW, db

def softmax_cross_entropy_grad(logits, y):
    """logits: (N, C), y: (N,) -> grad: (N, C)"""
    N = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs.astype(np.float32) / N

def evaluate(X, y, params, mean, std):
    N = X.shape[0]
    correct = 0
    for s in range(0, N, BATCH):
        xb = X[s:s+BATCH]
        yb = y[s:s+BATCH]
        xb = (xb - mean) / std
        xb = xb.reshape(-1, IN_H, IN_W, IN_CH)
        # forward
        h = conv_forward(xb, params['W1'], params['b1'])
        h = np.maximum(h, 0)
        pool = h.mean(axis=(1,2))  # (B, F)
        logits = pool @ params['W2'] + params['b2']
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / N

def train_split(X_tr, y_tr, X_val, y_val, F):
    rng = np.random.default_rng(SEED)
    # init
    k = KERNEL
    W1 = (rng.uniform(-1, 1, (F, k, k, IN_CH)) * math.sqrt(6.0 / (k*k*IN_CH))).astype(np.float32)
    b1 = np.zeros(F, np.float32)
    W2 = (rng.uniform(-1, 1, (F, OUT_CH)) * math.sqrt(6.0 / F)).astype(np.float32)
    b2 = np.zeros(OUT_CH, np.float32)
    params = {'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2}
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0
    n = X_tr.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    best_val = 0.0
    best_params = None
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            xb = (xb - mean) / std
            xb = xb.reshape(-1, IN_H, IN_W, IN_CH)
            # forward
            h = conv_forward(xb, params['W1'], params['b1'])
            h_relu = np.maximum(h, 0)
            pool = h_relu.mean(axis=(1,2))
            logits = pool @ params['W2'] + params['b2']
            # loss grad
            g = softmax_cross_entropy_grad(logits, yb)
            # backward
            # linear
            dW2 = pool.T @ g + L2 * params['W2']
            db2 = g.sum(axis=0)
            dpool = g @ params['W2'].T
            # pool grad
            dh_relu = dpool[:, None, None, :] / (IN_H * IN_W)
            # relu grad
            dh = dh_relu * (h > 0)
            # conv grad
            dx, dW1, db1 = conv_backward(dh, xb, params['W1'])
            dW1 += L2 * params['W1']
            # Adam update
            grads = {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}
            t += 1
            for key in params:
                m, v = state[key]
                gr = grads[key]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                params[key] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = evaluate(X_val, y_val, params, mean, std)
        if val_acc > best_val:
            best_val = val_acc
            best_params = {k: v.copy() for k, v in params.items()}
    return best_val, best_params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64 and C == 10

    # per-pixel normalization stats on full train (for final training)
    mean_full = X.mean(axis=0).astype(np.float32)
    std_full = X.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0

    # tuning split: last 20%
    n = X.shape[0]
    n_tune = n // 5
    X_tr, X_val = X[:-n_tune], X[-n_tune:]
    y_tr, y_val = y[:-n_tune], y[-n_tune:]

    # normalization stats on training portion only (for tuning)
    mean_tr = X_tr.mean(axis=0).astype(np.float32)
    std_tr = X_tr.std(axis=0).astype(np.float32)
    std_tr[std_tr == 0] = 1.0

    best_F = FILTER_CHOICES[0]
    best_acc = -1.0
    best_params = None
    for F in FILTER_CHOICES:
        acc, params = train_split(X_tr, y_tr, X_val, y_val, F)
        if acc > best_acc:
            best_acc = acc
            best_F = F
            best_params = params

    # final training on all data with best_F
    rng = np.random.default_rng(SEED)
    k = KERNEL
    W1 = (rng.uniform(-1, 1, (best_F, k, k, IN_CH)) * math.sqrt(6.0 / (k*k*IN_CH))).astype(np.float32)
    b1 = np.zeros(best_F, np.float32)
    W2 = (rng.uniform(-1, 1, (best_F, OUT_CH)) * math.sqrt(6.0 / best_F)).astype(np.float32)
    b2 = np.zeros(OUT_CH, np.float32)
    params = {'W1': W1, 'b1': b1, 'W2': W2, 'b2': b2}
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            xb = (xb - mean_full) / std_full
            xb = xb.reshape(-1, IN_H, IN_W, IN_CH)
            h = conv_forward(xb, params['W1'], params['b1'])
            h_relu = np.maximum(h, 0)
            pool = h_relu.mean(axis=(1,2))
            logits = pool @ params['W2'] + params['b2']
            g = softmax_cross_entropy_grad(logits, yb)
            dW2 = pool.T @ g + L2 * params['W2']
            db2 = g.sum(axis=0)
            dpool = g @ params['W2'].T
            dh_relu = dpool[:, None, None, :] / (IN_H * IN_W)
            dh = dh_relu * (h > 0)
            dx, dW1, db1 = conv_backward(dh, xb, params['W1'])
            dW1 += L2 * params['W1']
            grads = {'W1': dW1, 'b1': db1, 'W2': dW2, 'b2': db2}
            t += 1
            for key in params:
                m, v = state[key]
                gr = grads[key]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                params[key] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    # Header: magic, d, H, W, F, C, k, pad, stride
    hdr = struct.pack("<9i", 0x434E4E31, d, IN_H, IN_W, best_F, C, KERNEL, PAD, STRIDE)
    out = hdr
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += params['W1'].astype("<f4").tobytes()
    out += params['b1'].astype("<f4").tobytes()
    out += params['W2'].astype("<f4").tobytes()
    out += params['b2'].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, H, W, F, C, k, pad, stride
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][k][k][1], conv_b[F]
 *   float32 fc_w[F][C], fc_b[C]
 */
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
    if (nw < 36 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], W = hd[3], F = hd[4], C = hd[5];
    int k = hd[6], pad = hd[7], stride = hd[8];
    if (d != 64 || H != 8 || W != 8 || k != 3 || pad != 1 || stride != 1 || C != 10) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    long expected = 36 + 4L * (2L * d + (long)F * k * k * 1 + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 9);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * k * k * 1;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_buf = malloc(sizeof(float) * H * W);
    float *conv_out = malloc(sizeof(float) * H * W * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // normalize and lay out as HxW
        for (int p = 0; p < d; p++) {
            in_buf[p] = (xi[p] - mean[p]) / std[p];
        }

        // convolution: input HxWx1, weights Fxkxkx1, output HxWxF
        // We'll compute per filter, per output position
        int H_out = H, W_out = W; // with pad=1, stride=1, k=3
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + f * k * k;
            float bf = conv_b[f];
            for (int y = 0; y < H_out; y++) {
                for (int x_ = 0; x_ < W_out; x_++) {
                    float sum = bf;
                    for (int ky = 0; ky < k; ky++) {
                        int iy = y + ky - pad;
                        for (int kx = 0; kx < k; kx++) {
                            int ix = x_ + kx - pad;
                            if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                                float val = in_buf[iy * W + ix];
                                sum += val * wf[ky * k + kx];
                            }
                        }
                    }
                    // ReLU
                    conv_out[(y * W_out + x_) * F + f] = sum > 0.0f ? sum : 0.0f;
                }
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0.0f;
            for (int y = 0; y < H_out; y++) {
                for (int x_ = 0; x_ < W_out; x_++) {
                    s += conv_out[(y * W_out + x_) * F + f];
                }
            }
            pool[f] = s / (H_out * W_out);
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(in_buf);
    free(conv_out);
    free(pool);
    free(logits);
    return 0;
}
```