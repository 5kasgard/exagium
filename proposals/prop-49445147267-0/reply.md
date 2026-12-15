```hypothesis
Family: label-tinycnn. A tiny CNN (3x3 conv, 8 channels, ReLU, global avg pool, linear) on 8x8 reshaped input.
Why: Optdigits has strong spatial locality; CNNs exploit translation invariance and local correlation better than flat MLPs.
Failure: If dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear (~10k Ir/item).
```
```python
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def zscore_fit(X):
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    return mean, std

def zscore_apply(X, mean, std):
    return (X - mean) / std

def conv2d_forward(X, W, b):
    N = X.shape[0]
    X_pad = np.pad(X, ((0,0),(0,0),(1,1),(1,1)), mode='constant')
    windows = sliding_window_view(X_pad, (3,3), axis=(2,3))
    X_col = windows.reshape(N, 8, 8, 9)
    W_col = W.reshape(-1, 9)
    out = X_col @ W_col.T + b.reshape(1,1,1,-1)
    return np.transpose(out, (0, 3, 1, 2))

def relu(x):
    return np.maximum(x, 0)

def global_avg_pool(x):
    return x.mean(axis=(2,3))

def linear_forward(x, W, b):
    return x @ W.T + b

def softmax_cross_entropy_grad(logits, y):
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def train_model(X, y, X_val, y_val, lr, l2, epochs, batch_size):
    N, d = X.shape
    C = 10
    H = 8
    X_4d = X.reshape(N, 1, 8, 8)
    if X_val is not None:
        X_val_4d = X_val.reshape(-1, 1, 8, 8)
    rng = np.random.default_rng(SEED)
    W1 = rng.normal(0, math.sqrt(2.0 / 9), size=(H, 1, 3, 3)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(C, H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val_acc = -1
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, batch_size):
            idx = order[s:s+batch_size]
            x = X_4d[idx]
            yy = y[idx]
            conv_out = conv2d_forward(x, W1, b1)
            relu_out = relu(conv_out)
            pool_out = global_avg_pool(relu_out)
            logits = linear_forward(pool_out, W2, b2)
            g_logits = softmax_cross_entropy_grad(logits, yy)
            g_W2 = g_logits.T @ pool_out + l2 * W2
            g_b2 = g_logits.sum(axis=0)
            g_pool = g_logits @ W2
            g_relu = g_pool[:, :, None, None] / 64.0
            g_conv = g_relu * (conv_out > 0)
            x_pad = np.pad(x, ((0,0),(0,0),(1,1),(1,1)), mode='constant')
            windows = sliding_window_view(x_pad, (3,3), axis=(2,3))
            X_col = windows.reshape(len(idx), 8, 8, 9)
            g_conv_t = np.transpose(g_conv, (0, 2, 3, 1))
            g_W1 = np.einsum('bijh,bijk->hk', g_conv_t, X_col) + l2 * W1.reshape(H, -1)
            g_W1 = g_W1.reshape(H, 1, 3, 3)
            g_b1 = g_conv.sum(axis=(0,2,3))
            grads = [g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        if X_val is not None:
            val_conv = conv2d_forward(X_val_4d, W1, b1)
            val_relu = relu(val_conv)
            val_pool = global_avg_pool(val_relu)
            val_logits = linear_forward(val_pool, W2, b2)
            val_pred = val_logits.argmax(axis=1)
            val_acc = (val_pred == y_val).mean()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = [p.copy() for p in params]
    if best_params is not None:
        params = best_params
    return params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]
    n_tune = N // 5
    idx = np.arange(N)
    train_idx = idx[:-n_tune]
    tune_idx = idx[-n_tune:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]
    mean, std = zscore_fit(X_train)
    X_train_n = zscore_apply(X_train.astype(np.float32), mean, std)
    X_tune_n = zscore_apply(X_tune.astype(np.float32), mean, std)
    X_all_n = zscore_apply(X.astype(np.float32), mean, std)
    configs = [
        {"lr": 1e-3, "l2": 1e-4, "epochs": 50, "batch": 64},
        {"lr": 3e-3, "l2": 1e-4, "epochs": 50, "batch": 64},
        {"lr": 1e-2, "l2": 1e-4, "epochs": 50, "batch": 64},
        {"lr": 3e-3, "l2": 1e-3, "epochs": 50, "batch": 64},
        {"lr": 3e-3, "l2": 1e-4, "epochs": 100, "batch": 64},
    ]
    best_cfg = None
    best_acc = -1
    best_params = None
    for cfg in configs:
        params = train_model(X_train_n, y_train, X_tune_n, y_tune,
                            cfg["lr"], cfg["l2"], cfg["epochs"], cfg["batch"])
        W1, b1, W2, b2 = params
        tune_conv = conv2d_forward(X_tune_n.reshape(-1,1,8,8), W1, b1)
        tune_relu = relu(tune_conv)
        tune_pool = global_avg_pool(tune_relu)
        tune_logits = linear_forward(tune_pool, W2, b2)
        tune_pred = tune_logits.argmax(axis=1)
        acc = (tune_pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params
    final_params = train_model(X_all_n, y, None, None,
                              best_cfg["lr"], best_cfg["l2"], best_cfg["epochs"], best_cfg["batch"])
    W1, b1, W2, b2 = final_params
    magic = 0x434E4E31
    d = 64
    C = 10
    H = 8
    out = struct.pack("<4i", magic, d, C, H)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], H = hd[3];
    if (d != 64 || C != 10 || H != 8) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + (long)d * 4 * 2 + (long)H * 1 * 3 * 3 * 4 + (long)H * 4 + (long)C * H * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    float *ptr = (float *)(hd + 4);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *W1 = ptr; ptr += H * 1 * 3 * 3;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += C * H;
    float *b2 = ptr;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float input[64];
    float conv_in[1][10][10];
    float conv_out[8][8][8];
    float relu_out[8][8][8];
    float pool_out[8];
    float logits[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            input[j] = (xi[j] - mean[j]) / std[j];
        }
        memset(conv_in, 0, sizeof(conv_in));
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) {
                conv_in[0][r+1][c+1] = input[r*8 + c];
            }
        }
        for (int f = 0; f < H; f++) {
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float sum = b1[f];
                    for (int dr = 0; dr < 3; dr++) {
                        for (int dc = 0; dc < 3; dc++) {
                            float w = W1[((f * 1 + 0) * 3 + dr) * 3 + dc];
                            sum += conv_in[0][r+dr][c+dc] * w;
                        }
                    }
                    conv_out[f][r][c] = sum;
                    relu_out[f][r][c] = sum > 0 ? sum : 0;
                }
            }
        }
        for (int f = 0; f < H; f++) {
            float sum = 0;
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    sum += relu_out[f][r][c];
                }
            }
            pool_out[f] = sum / 64.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int f = 0; f < H; f++) {
                sum += pool_out[f] * W2[c * H + f];
            }
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```