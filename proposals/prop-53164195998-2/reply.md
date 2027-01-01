```hypothesis
Propose a small convolutional neural network (label-cnn) with two conv layers (8 and 16 filters, 3x3, ReLU, 2x2 maxpool) and a dense layer. The 8x8 ordinal pixel input is well-suited for local weight sharing, and the model has only ~2k parameters, enabling fast inference. It should exceed label-gbdt's 0.9791 dev accuracy while costing fewer instructions per item. Failure: dev accuracy < 0.975 or Ir/item > 50k.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR_CANDIDATES = [0.01, 0.001, 0.0001]
BATCH = 64
EPOCHS_TUNE = 20
EPOCHS_FULL = 100
L2 = 1e-4
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8

# Architecture
C1 = 8
C2 = 16
K = 3
POOL = 2
FC_OUT = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kh, kw, pad, stride):
    N, C, H, W = x.shape
    oh = (H + 2*pad - kh)//stride + 1
    ow = (W + 2*pad - kw)//stride + 1
    x_padded = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')
    cols = np.zeros((N, C, kh, kw, oh, ow), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, i, j, :, :] = x_padded[:, :, i:i+oh*stride:stride, j:j+ow*stride:stride]
    return cols.reshape(N, -1, oh, ow)

def col2im(cols, x_shape, kh, kw, pad, stride):
    N, C, H, W = x_shape
    oh = (H + 2*pad - kh)//stride + 1
    ow = (W + 2*pad - kw)//stride + 1
    cols_reshaped = cols.reshape(N, C, kh, kw, oh, ow)
    x_padded = np.zeros((N, C, H+2*pad, W+2*pad), dtype=cols.dtype)
    for i in range(kh):
        for j in range(kw):
            x_padded[:, :, i:i+oh*stride:stride, j:j+ow*stride:stride] += cols_reshaped[:, :, i, j, :, :]
    if pad > 0:
        return x_padded[:, :, pad:-pad, pad:-pad]
    return x_padded

def conv_forward(x, w, b, pad, stride):
    N, C, H, W = x.shape
    OC, _, KH, KW = w.shape
    OH = (H + 2*pad - KH)//stride + 1
    OW = (W + 2*pad - KW)//stride + 1
    cols = im2col(x, KH, KW, pad, stride)
    w_row = w.reshape(OC, -1)
    out = np.tensordot(cols, w_row.T, axes=([1], [1]))
    out = np.transpose(out, (0, 3, 1, 2))
    out += b.reshape(1, OC, 1, 1)
    return out, cols

def conv_backward(dout, cols, w, x_shape, pad, stride):
    N, OC, OH, OW = dout.shape
    _, C, KH, KW = w.shape
    w_row = w.reshape(OC, -1)
    dw = np.tensordot(dout.transpose(0,2,3,1), cols.transpose(0,2,3,1), axes=([0,1,2], [0,1,2]))
    db = dout.sum(axis=(0,2,3))
    dx_cols = np.tensordot(dout.transpose(0,2,3,1), w_row, axes=([3], [0]))
    dx_cols = dx_cols.transpose(0,3,1,2)
    dx = col2im(dx_cols, x_shape, KH, KW, pad, stride)
    return dx, dw, db

def maxpool_forward(x, pool_size, stride):
    N, C, H, W = x.shape
    OH = (H - pool_size)//stride + 1
    OW = (W - pool_size)//stride + 1
    out = np.zeros((N, C, OH, OW))
    argmax = np.zeros((N, C, OH, OW, 2), dtype=int)
    for i in range(OH):
        for j in range(OW):
            h_start = i * stride
            h_end = h_start + pool_size
            w_start = j * stride
            w_end = w_start + pool_size
            window = x[:, :, h_start:h_end, w_start:w_end]
            out[:, :, i, j] = window.max(axis=(2,3))
            window_flat = window.reshape(N, C, -1)
            idx_flat = window_flat.argmax(axis=2)
            argmax[:, :, i, j, 0] = idx_flat // pool_size
            argmax[:, :, i, j, 1] = idx_flat % pool_size
    return out, argmax

def maxpool_backward(dout, argmax, x_shape, pool_size, stride):
    N, C, H, W = x_shape
    OH = (H - pool_size)//stride + 1
    OW = (W - pool_size)//stride + 1
    dx = np.zeros(x_shape)
    for i in range(OH):
        for j in range(OW):
            h_start = i * stride
            w_start = j * stride
            for n in range(N):
                for c in range(C):
                    dh, dw = argmax[n, c, i, j]
                    dx[n, c, h_start+dh, w_start+dw] += dout[n, c, i, j]
    return dx

def relu_forward(x):
    return np.maximum(x, 0), (x > 0)

def relu_backward(dout, mask):
    return dout * mask

def dense_forward(x, w, b):
    out = x @ w + b
    return out, x

def dense_backward(dout, x, w):
    dx = dout @ w.T
    dw = x.T @ dout
    db = dout.sum(axis=0)
    return dx, dw, db

def softmax_cross_entropy(logits, y):
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    N = logits.shape[0]
    loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
    dlogits = probs
    dlogits[np.arange(N), y] -= 1
    dlogits /= N
    return loss, dlogits

def accuracy(logits, y):
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def initialize_params(rng, input_channels=1):
    scale = math.sqrt(2.0 / (input_channels * K * K))
    conv1_w = rng.normal(0, scale, (C1, input_channels, K, K)).astype(np.float32)
    conv1_b = np.zeros(C1, np.float32)
    scale = math.sqrt(2.0 / (C1 * K * K))
    conv2_w = rng.normal(0, scale, (C2, C1, K, K)).astype(np.float32)
    conv2_b = np.zeros(C2, np.float32)
    dense_in = 4 * C2
    scale = math.sqrt(2.0 / dense_in)
    dense_w = rng.normal(0, scale, (dense_in, FC_OUT)).astype(np.float32)
    dense_b = np.zeros(FC_OUT, np.float32)
    return conv1_w, conv1_b, conv2_w, conv2_b, dense_w, dense_b

def forward_pass(X, params, mean, std):
    X_norm = (X - mean) / std
    X_4d = X_norm.reshape(-1, 1, 8, 8)
    conv1_w, conv1_b, conv2_w, conv2_b, dense_w, dense_b = params
    out1, cols1 = conv_forward(X_4d, conv1_w, conv1_b, pad=1, stride=1)
    out1_relu, mask1 = relu_forward(out1)
    out_pool1, argmax1 = maxpool_forward(out1_relu, pool_size=2, stride=2)
    out2, cols2 = conv_forward(out_pool1, conv2_w, conv2_b, pad=1, stride=1)
    out2_relu, mask2 = relu_forward(out2)
    out_pool2, argmax2 = maxpool_forward(out2_relu, pool_size=2, stride=2)
    flat = out_pool2.reshape(out_pool2.shape[0], -1)
    logits, _ = dense_forward(flat, dense_w, dense_b)
    return logits, (cols1, mask1, argmax1, cols2, mask2, argmax2, flat)

def backward_pass(dlogits, cache, params, X_shape):
    cols1, mask1, argmax1, cols2, mask2, argmax2, flat = cache
    conv1_w, conv1_b, conv2_w, conv2_b, dense_w, dense_b = params
    dflat, d_dense_w, d_dense_b = dense_backward(dlogits, flat, dense_w)
    dpool2 = dflat.reshape(*argmax2.shape[:3], -1)
    dpool2 = dpool2.reshape(-1, C2, 2, 2)
    drelu2 = maxpool_backward(dpool2, argmax2, (dpool2.shape[0], C2, 4, 4), pool_size=2, stride=2)
    dconv2 = relu_backward(drelu2, mask2)
    dpool1, d_conv2_w, d_conv2_b = conv_backward(dconv2, cols2, conv2_w, (dpool2.shape[0], C1, 4, 4), pad=1, stride=1)
    dpool1 = maxpool_backward(dpool1, argmax1, (dpool1.shape[0], C1, 8, 8), pool_size=2, stride=2)
    dconv1 = relu_backward(dpool1, mask1)
    dX, d_conv1_w, d_conv1_b = conv_backward(dconv1, cols1, conv1_w, X_shape, pad=1, stride=1)
    return dX, d_conv1_w, d_conv1_b, d_conv2_w, d_conv2_b, d_dense_w, d_dense_b

def train_epoch(X, y, params, mean, std, rng, lr, l2, batch_size, adam_state, t):
    n = X.shape[0]
    order = rng.permutation(n)
    total_loss = 0.0
    for s in range(0, n, batch_size):
        idx = order[s:s+batch_size]
        xb = X[idx]
        yb = y[idx]
        logits, cache = forward_pass(xb, params, mean, std)
        loss, dlogits = softmax_cross_entropy(logits, yb)
        total_loss += loss * len(yb)
        dX, d_conv1_w, d_conv1_b, d_conv2_w, d_conv2_b, d_dense_w, d_dense_b = backward_pass(dlogits, cache, params, xb.shape)
        grads = [d_conv1_w, d_conv1_b, d_conv2_w, d_conv2_b, d_dense_w, d_dense_b]
        for i, (p, gr) in enumerate(zip(params, grads)):
            gr += l2 * p
            m, v = adam_state[i]
            m *= ADAM_BETA1; m += (1 - ADAM_BETA1) * gr
            v *= ADAM_BETA2; v += (1 - ADAM_BETA2) * gr * gr
            m_hat = m / (1 - ADAM_BETA1 ** t)
            v_hat = v / (1 - ADAM_BETA2 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + ADAM_EPS)
            t += 1
    return total_loss / n, t

def evaluate(X, y, params, mean, std):
    logits, _ = forward_pass(X, params, mean, std)
    return accuracy(logits, y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_train_norm = (X_train - mean) / std
    X_val_norm = (X_val - mean) / std
    best_lr = LR_CANDIDATES[0]
    best_acc = -1.0
    for lr in LR_CANDIDATES:
        rng = np.random.default_rng(SEED)
        params = initialize_params(rng)
        adam_state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 1
        for epoch in range(EPOCHS_TUNE):
            _, t = train_epoch(X_train_norm, y_train, params, mean, std, rng, lr, L2, BATCH, adam_state, t)
        acc = evaluate(X_val_norm, y_val, params, mean, std)
        if acc > best_acc:
            best_acc = acc
            best_lr = lr
    mean_full = X.mean(axis=0).astype(np.float32)
    std_full = X.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    X_full_norm = (X - mean_full) / std_full
    rng = np.random.default_rng(SEED)
    params = initialize_params(rng)
    adam_state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 1
    for epoch in range(EPOCHS_FULL):
        _, t = train_epoch(X_full_norm, y, params, mean_full, std_full, rng, best_lr, L2, BATCH, adam_state, t)
    conv1_w, conv1_b, conv2_w, conv2_b, dense_w, dense_b = params
    magic = 0x434E4E31
    out = struct.pack("<I", magic)
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += conv1_w.astype("<f4").tobytes()
    out += conv1_b.astype("<f4").tobytes()
    out += conv2_w.astype("<f4").tobytes()
    out += conv2_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    if (*pos + 4 > n) { fprintf(stderr,