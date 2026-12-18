```hypothesis
We propose a 1D convolutional family (label-conv1d) with a small number of filters, ReLU, global max pooling, and a linear classifier. This architecture captures local temporal patterns (spikes, level shifts, frequency changes) with translation invariance, which suits the anomaly detection task. It has few parameters (e.g., 16 filters × kernel 5 = 80 conv weights + 16 bias + 32 fc weights + 2 bias = 130 params) and low inference cost (≈5k multiply-adds per item). If dev accuracy does not exceed label-linear, or if CPU cost per item is significantly higher, the hypothesis is falsified.
```

```python
"""1D CNN family for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: input (64) -> Conv1D (F filters, kernel K) -> ReLU -> GlobalMaxPool -> Linear (C=2).
Hyperparameters (F, K) chosen on last 20% tuning split, then retrained on all train.
Weights format: magic 0x434F4E56, int32 d, K, F, C; float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
FILTERS_GRID = [8, 16, 32]
KERNEL_GRID = [3, 5]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X):
    # X: (n, d) uint8 -> float32 [-1, 1]
    return (X.astype(np.float32) - 127.5) / 127.5

def conv1d_forward(X, W, b):
    # X: (n, d), W: (F, K), b: (F) -> (n, d-K+1, F)
    n, d = X.shape
    F, K = W.shape
    out_len = d - K + 1
    out = np.zeros((n, out_len, F), np.float32)
    for f in range(F):
        for t in range(out_len):
            out[:, t, f] = X[:, t:t+K] @ W[f] + b[f]
    return out

def conv1d_backward(dout, X, W):
    # dout: (n, out_len, F), X: (n, d), W: (F, K)
    n, d = X.shape
    F, K = W.shape
    out_len = d - K + 1
    dW = np.zeros_like(W)
    db = np.zeros(F, np.float32)
    dX = np.zeros_like(X)
    for f in range(F):
        db[f] = dout[:, :, f].sum()
        for t in range(out_len):
            dW[f] += (X[:, t:t+K].T @ dout[:, t, f]).astype(np.float32)
            dX[:, t:t+K] += dout[:, t, f][:, None] * W[f]
    return dX, dW, db

def linear_forward(X, W, b):
    # X: (n, F), W: (F, C), b: (C) -> (n, C)
    return X @ W + b

def linear_backward(dout, X, W):
    # dout: (n, C), X: (n, F), W: (F, C)
    dW = X.T @ dout
    db = dout.sum(axis=0)
    dX = dout @ W.T
    return dX, dW, db

def softmax_cross_entropy(logits, y):
    # logits: (n, C), y: (n,) int
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad.astype(np.float32)

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_model(X, y, F, K, C, epochs, rng):
    d = X.shape[1]
    out_len = d - K + 1
    # init
    scale = math.sqrt(6.0 / K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    scale2 = math.sqrt(6.0 / F)
    fc_w = (rng.uniform(-1, 1, (F, C)) * scale2).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            conv_out = conv1d_forward(xb, conv_w, conv_b)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)  # (batch, F)
            logits = linear_forward(pool_out, fc_w, fc_b)
            loss, grad = softmax_cross_entropy(logits, yb)
            # backward
            dpool, dfc_w, dfc_b = linear_backward(grad, pool_out, fc_w)
            drelu = np.zeros_like(conv_out)
            for f in range(F):
                max_idx = conv_out[:, :, f].argmax(axis=1)
                drelu[np.arange(len(yb)), max_idx, f] = dpool[:, f]
            drelu[conv_out <= 0] = 0
            dx, dconv_w, dconv_b = conv1d_backward(drelu, xb, conv_w)
            # L2
            dconv_w += L2 * conv_w
            dfc_w += L2 * fc_w
            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def evaluate(X, y, params):
    conv_w, conv_b, fc_w, fc_b = params
    conv_out = conv1d_forward(X, conv_w, conv_b)
    relu_out = np.maximum(conv_out, 0)
    pool_out = relu_out.max(axis=1)
    logits = linear_forward(pool_out, fc_w, fc_b)
    return accuracy(logits, y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    Xf = normalize(X)
    n = Xf.shape[0]
    tune_size = int(0.2 * n)
    train_X, train_y = Xf[:-tune_size], y[:-tune_size]
    tune_X, tune_y = Xf[-tune_size:], y[-tune_size:]
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_F, best_K = None, None
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_X)))
    for F in FILTERS_GRID:
        for K in KERNEL_GRID:
            if K > d:
                continue
            params = train_model(train_X, train_y, F, K, C, epochs, rng)
            acc = evaluate(tune_X, tune_y, params)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_F, best_K = F, K
    # retrain on all data
    final_params = train_model(Xf, y, best_F, best_K, C, epochs, rng)
    conv_w, conv_b, fc_w, fc_b = final_params
    # pack weights
    out = struct.pack("<5i", 0x434F4E56, d, best_K, best_F, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class index.
 * Weights format: magic 0x434F4E56, int32 d, K, F, C; float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize to [-1,1]
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;
        // conv1d + ReLU
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            pool_out[f] = -INFINITY;
            for (int t = 0; t < out_len; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) sum += xf[t + kk] * conv_w[(long)f * K + kk];
                float val = sum > 0.0f ? sum : 0.0f;
                if (val > pool_out[f]) pool_out[f] = val;
            }
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_w[(long)f * C + c];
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