```hypothesis
We propose label-cnn1: a tiny CNN with one 3x3 convolution (8 filters, padding=1), ReLU, 2x2 max-pooling, and a fully-connected layer. The 8x8 digit structure suits convolution; the model has ~1.5K parameters for fast inference. It should beat label-gbdt (0.9791) and approach label-mlp2l (0.9864) at lower CPU cost. Failure if dev accuracy < 0.9791.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)

# Hyperparameter grid for tuning split
LR_CANDIDATES = [0.01, 0.005, 0.001]
EPOCH_CANDIDATES = [30, 50, 100]
BATCH = 64
FILTERS = 8
KERNEL = 3
POOL = 2
CLASSES = 10
IN_H, IN_W, IN_C = 8, 8, 1
CONV_H = IN_H  # padding=1, stride=1
CONV_W = IN_W
POOL_H = CONV_H // POOL
POOL_W = CONV_W // POOL
FC_IN = FILTERS * POOL_H * POOL_W

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / (std + 1e-8)

def conv_forward(x, w, b):
    # x: (N, 1, H, W), w: (F, 1, K, K), b: (F,)
    N, _, H, W = x.shape
    F, _, K, _ = w.shape
    pad = K // 2
    out = np.zeros((N, F, H, W), dtype=np.float32)
    xp = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    for n in range(N):
        for f in range(F):
            for i in range(H):
                for j in range(W):
                    patch = xp[n, 0, i:i+K, j:j+K]
                    out[n, f, i, j] = np.sum(patch * w[f, 0]) + b[f]
    return out

def conv_backward(dout, x, w):
    N, _, H, W = x.shape
    F, _, K, _ = w.shape
    pad = K // 2
    dx = np.zeros_like(x)
    dw = np.zeros_like(w)
    db = np.zeros(F, dtype=np.float32)
    xp = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    for n in range(N):
        for f in range(F):
            db[f] += np.sum(dout[n, f])
            for i in range(H):
                for j in range(W):
                    patch = xp[n, 0, i:i+K, j:j+K]
                    dw[f, 0] += dout[n, f, i, j] * patch
                    dx[n, 0, i:i+K, j:j+K] += dout[n, f, i, j] * w[f, 0]
    return dx, dw, db

def relu_forward(x):
    return np.maximum(x, 0)

def relu_backward(dout, x):
    return dout * (x > 0)

def maxpool_forward(x, pool=2):
    N, C, H, W = x.shape
    out_H, out_W = H // pool, W // pool
    out = np.zeros((N, C, out_H, out_W), dtype=np.float32)
    argmax = np.zeros((N, C, out_H, out_W, 2), dtype=np.int32)
    for n in range(N):
        for c in range(C):
            for i in range(out_H):
                for j in range(out_W):
                    h_start, w_start = i*pool, j*pool
                    patch = x[n, c, h_start:h_start+pool, w_start:w_start+pool]
                    max_val = np.max(patch)
                    out[n, c, i, j] = max_val
                    idx = np.argmax(patch)
                    argmax[n, c, i, j, 0] = h_start + idx // pool
                    argmax[n, c, i, j, 1] = w_start + idx % pool
    return out, argmax

def maxpool_backward(dout, argmax, x_shape):
    N, C, H, W = x_shape
    pool = 2
    dx = np.zeros(x_shape, dtype=np.float32)
    for n in range(N):
        for c in range(C):
            for i in range(dout.shape[2]):
                for j in range(dout.shape[3]):
                    h, w = argmax[n, c, i, j]
                    dx[n, c, h, w] += dout[n, c, i, j]
    return dx

def fc_forward(x, w, b):
    return x @ w + b

def fc_backward(dout, x, w):
    dx = dout @ w.T
    dw = x.T @ dout
    db = np.sum(dout, axis=0)
    return dx, dw, db

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    return loss, dlogits

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def train_epoch(X, y, params, opt_state, lr):
    W_conv, b_conv, W_fc, b_fc = params
    m_Wc, v_Wc, m_bc, v_bc, m_Wf, v_Wf, m_bf, v_bf = opt_state
    t = 0
    N = X.shape[0]
    order = RNG.permutation(N)
    total_loss = 0.0
    for s in range(0, N, BATCH):
        idx = order[s:s+BATCH]
        x_batch = X[idx]
        y_batch = y[idx]
        # forward
        conv_out = conv_forward(x_batch, W_conv, b_conv)
        relu_out = relu_forward(conv_out)
        pool_out, argmax = maxpool_forward(relu_out)
        flat = pool_out.reshape(len(idx), -1)
        logits = fc_forward(flat, W_fc, b_fc)
        loss, dlogits = softmax_cross_entropy(logits, y_batch)
        total_loss += loss * len(idx)
        # backward
        dflat, dW_fc, db_fc = fc_backward(dlogits, flat, W_fc)
        dpool = dflat.reshape(pool_out.shape)
        drelu = maxpool_backward(dpool, argmax, relu_out.shape)
        dconv = relu_backward(drelu, conv_out)
        dx, dW_conv, db_conv = conv_backward(dconv, x_batch, W_conv)
        # Adam update
        t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for param, grad, m, v in [
            (W_conv, dW_conv, m_Wc, v_Wc),
            (b_conv, db_conv, m_bc, v_bc),
            (W_fc, dW_fc, m_Wf, v_Wf),
            (b_fc, db_fc, m_bf, v_bf)
        ]:
            m *= beta1; m += (1 - beta1) * grad
            v *= beta2; v += (1 - beta2) * grad * grad
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return total_loss / N, params, (m_Wc, v_Wc, m_bc, v_bc, m_Wf, v_Wf, m_bf, v_bf)

def evaluate(X, y, params):
    W_conv, b_conv, W_fc, b_fc = params
    conv_out = conv_forward(X, W_conv, b_conv)
    relu_out = relu_forward(conv_out)
    pool_out, _ = maxpool_forward(relu_out)
    flat = pool_out.reshape(X.shape[0], -1)
    logits = fc_forward(flat, W_fc, b_fc)
    return accuracy(logits, y)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]
    # per-pixel normalization on full training set (for final training)
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    X_norm = normalize(X_bytes.astype(np.float32), mean, std).reshape(-1, 1, IN_H, IN_W)
    # tuning split: last 20%
    split = int(0.8 * N)
    X_train, X_val = X_norm[:split], X_norm[split:]
    y_train, y_val = y[:split], y[split:]

    best_acc = -1.0
    best_lr = LR_CANDIDATES[0]
    best_epochs = EPOCH_CANDIDATES[0]
    best_params = None

    for lr in LR_CANDIDATES:
        for epochs in EPOCH_CANDIDATES:
            # init params
            W_conv = (RNG.uniform(-1, 1, (FILTERS, 1, KERNEL, KERNEL)) * math.sqrt(6.0 / (KERNEL*KERNEL))).astype(np.float32)
            b_conv = np.zeros(FILTERS, np.float32)
            W_fc = (RNG.uniform(-1, 1, (FC_IN, CLASSES)) * math.sqrt(6.0 / FC_IN)).astype(np.float32)
            b_fc = np.zeros(CLASSES, np.float32)
            params = [W_conv, b_conv, W_fc, b_fc]
            opt_state = [np.zeros_like(p) for p in params] * 2  # m and v for each
            opt_state = [np.zeros_like(W_conv), np.zeros_like(W_conv),
                         np.zeros_like(b_conv), np.zeros_like(b_conv),
                         np.zeros_like(W_fc), np.zeros_like(W_fc),
                         np.zeros_like(b_fc), np.zeros_like(b_fc)]
            for _ in range(epochs):
                train_epoch(X_train, y_train, params, opt_state, lr)
            acc = evaluate(X_val, y_val, params)
            if acc > best_acc:
                best_acc = acc
                best_lr = lr
                best_epochs = epochs
                best_params = [p.copy() for p in params]

    # retrain on all data with best hyperparameters
    W_conv = (RNG.uniform(-1, 1, (FILTERS, 1, KERNEL, KERNEL)) * math.sqrt(6.0 / (KERNEL*KERNEL))).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_fc = (RNG.uniform(-1, 1, (FC_IN, CLASSES)) * math.sqrt(6.0 / FC_IN)).astype(np.float32)
    b_fc = np.zeros(CLASSES, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    opt_state = [np.zeros_like(p) for p in params] * 2
    opt_state = [np.zeros_like(W_conv), np.zeros_like(W_conv),
                 np.zeros_like(b_conv), np.zeros_like(b_conv),
                 np.zeros_like(W_fc), np.zeros_like(W_fc),
                 np.zeros_like(b_fc), np.zeros_like(b_fc)]
    for _ in range(best_epochs):
        train_epoch(X_norm, y, params, opt_state, best_lr)

    W_conv, b_conv, W_fc, b_fc = params
    # write weights.bin
    magic = 0x434E4E31  # 'CNN1' little-endian
    header = struct.pack("<7i", magic, FILTERS, KERNEL, CLASSES, IN_H, IN_W, IN_C)
    # mean, std (64 each)
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    # conv weights (F,1,K,K) -> flatten
    body += W_conv.astype("<f4").tobytes()
    body += b_conv.astype("<f4").tobytes()
    # fc weights (FC_IN, C)
    body += W_fc.astype("<f4").tobytes()
    body += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], K = hd[2], C = hd[3], IN_H = hd[4], IN_W = hd[5], IN_C = hd[6];
    if (F != 8 || K != 3 || C != 10 || IN_H != 8 || IN_W != 8 || IN_C != 1) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    const int CONV_H = IN_H, CONV_W = IN_W;
    const int POOL = 2;
    const int POOL_H = CONV_H / POOL, POOL_W = CONV_W / POOL;
    const int FC_IN = F * POOL_H * POOL_W;
    const long expected_floats = 2L * IN_H * IN_W + (long)F * K * K + F + (long)FC_IN * C + C;
    const long expected_bytes = 28 + expected_floats * 4;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 7);
    const float *mean = ptr; ptr += 64;
    const float *std  = ptr; ptr += 64;
    const float *W_conv = ptr; ptr += F * K * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_fc = ptr; ptr += FC_IN * C;
    const float *b_fc = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc(F * CONV_H * CONV_W * sizeof(float));
    float *relu_out = malloc(F * CONV_H * CONV_W * sizeof(float));
    float *pool_out = malloc(F * POOL_H * POOL_W * sizeof(float));
    float *fc_in = malloc(FC_IN * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int *argmax_h = malloc(F * POOL_H * POOL_W * sizeof(int));
    int *argmax_w = malloc(F * POOL_H * POOL_W * sizeof(int));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize input
        float in[64];
        for (int p = 0; p < 64; p++) in[p] = (xi[p] - mean[p]) / (std[p] + 1e-8f);

        // conv forward (padding=1)
        for (int f = 0; f < F; f++) {
            for (int h = 0; h < CONV_H; h++) {
                for (int w = 0; w < CONV_W; w++) {
                    float sum = b_conv[f];
                    for (int kh = 0; kh < K; kh++) {
                        int ih = h + kh - 1;
                        for (int kw = 0; kw < K; kw++) {
                            int iw = w + kw - 1;
                            if (ih >= 0 && ih < IN_H && iw >= 0 && iw < IN_W) {
                                float val = in[ih * IN_W + iw];
                                sum += val * W_conv[f * K * K + kh * K + kw];
                            }
                        }
                    }
                    conv_out[f * CONV_H * CONV_W + h * CONV_W + w] = sum;
                }
            }
        }

        // ReLU
        for (int idx = 0; idx < F * CONV_H * CONV_W; idx++) {
            float v = conv_out[idx];
            relu_out[idx] = v > 0 ? v : 0;
        }

        // maxpool 2x2
        for (int f = 0; f < F; f++) {
            for (int ph = 0; ph < POOL_H; ph++) {
                for (int pw = 0; pw < POOL_W; pw++) {
                    float maxv = -1e30f;
                    int max_h = 0, max_w = 0;
                    for (int kh = 0; kh < POOL; kh++) {
                        for (int kw = 0; kw < POOL; kw++) {
                            int h = ph * POOL + kh;
                            int w = pw * POOL + kw;
                            float v = relu_out[f * CONV_H * CONV_W + h * CONV_W + w];
                            if (v > maxv) { maxv = v; max_h = h; max_w = w; }
                        }
                    }
                    pool_out[f * POOL_H * POOL_W + ph * POOL_W + pw] = maxv;
                    argmax_h[f * POOL_H * POOL_W + ph * POOL_W + pw] = max_h;
                    argmax_w[f * POOL_H * POOL_W + ph * POOL_W + pw] = max_w;
                }
            }
        }

        // flatten and fc
        for (int c = 0; c < C; c++) logits[c] = b_fc[c];
        for (int f = 0; f < F; f++) {
            for (int ph = 0; ph < POOL_H; ph++) {
                for (int pw = 0; pw < POOL_W; pw++) {
                    int idx = f * POOL_H * POOL_W + ph * POOL_W + pw;
                    float v = pool_out[idx];
                    for (int c = 0; c < C; c++) {
                        logits[c] += v * W_fc[idx * C + c];
                    }
                }
            }
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```