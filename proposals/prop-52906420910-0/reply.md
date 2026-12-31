```hypothesis
Family: anocnn — a tiny 1D CNN (8 filters, kernel 5, global average pooling, linear head).
Why: anomalies are local (spike, level shift) or spectral (frequency change); a small convolutional front-end captures these patterns better than per-byte linear models while staying extremely cheap.
Failure signal: if dev accuracy ≤ label-linear (≈0.9695) or instructions/item exceed 10k, the inductive bias is wrong or the model is too large.
```
```python
import json, math, struct, sys
import numpy as np

# Architecture
D = 64          # input length
F = 8           # number of filters
K = 5           # kernel size
C = 2           # classes
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
VAL_SPLIT = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):
    # x: uint8 [N, D] -> float32 [-1, 1]
    return (x.astype(np.float32) - 127.5) / 127.5

def init_params(rng):
    # conv: [F, K], bias [F]; linear: [C, F], bias [C]
    conv_w = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w  = rng.normal(0, math.sqrt(2.0 / F), (C, F)).astype(np.float32)
    lin_b  = np.zeros(C, np.float32)
    return conv_w, conv_b, lin_w, lin_b

def forward(x, conv_w, conv_b, lin_w, lin_b):
    # x: [N, D]
    N = x.shape[0]
    # conv with zero padding (same)
    pad = K // 2
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    conv_out = np.zeros((N, D, F), np.float32)
    for f in range(F):
        for t in range(D):
            conv_out[:, t, f] = np.dot(x_pad[:, t:t+K], conv_w[f]) + conv_b[f]
    relu = np.maximum(conv_out, 0)
    # global average pooling
    gap = relu.mean(axis=1)  # [N, F]
    logits = gap @ lin_w.T + lin_b  # [N, C]
    return logits, gap, relu

def loss_grad(logits, y):
    # logits [N, C], y [N]
    N = logits.shape[0]
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    probs /= N
    loss = -np.log(np.maximum(probs[np.arange(N), y] + 1.0, 1e-12)).mean()
    return loss, probs.astype(np.float32)

def backward(x, gap, relu, grad_logits, conv_w, conv_b, lin_w, lin_b):
    N = x.shape[0]
    # linear grad
    grad_lin_w = grad_logits.T @ gap + L2 * lin_w
    grad_lin_b = grad_logits.sum(axis=0)
    grad_gap = grad_logits @ lin_w  # [N, F]
    # gap grad -> relu grad
    grad_relu = grad_gap[:, None, :] / D  # [N, 1, F] broadcast to [N, D, F]
    # ReLU mask
    grad_relu *= (relu > 0)
    # conv grad
    grad_conv_w = np.zeros_like(conv_w)
    grad_conv_b = np.zeros_like(conv_b)
    pad = K // 2
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    for f in range(F):
        for t in range(D):
            grad_conv_w[f] += np.dot(grad_relu[:, t, f], x_pad[:, t:t+K])
            grad_conv_b[f] += grad_relu[:, t, f].sum()
    grad_conv_w += L2 * conv_w
    return grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b

def adam_step(params, grads, m, v, t, lr):
    new_params = []
    new_m = []
    new_v = []
    for p, g, mt, vt in zip(params, grads, m, v):
        mt = 0.9 * mt + 0.1 * g
        vt = 0.999 * vt + 0.001 * g * g
        mt_hat = mt / (1 - 0.9 ** t)
        vt_hat = vt / (1 - 0.999 ** t)
        p = p - lr * mt_hat / (np.sqrt(vt_hat) + 1e-8)
        new_params.append(p)
        new_m.append(mt)
        new_v.append(vt)
    return new_params, new_m, new_v

def evaluate(x, y, params):
    logits, _, _ = forward(x, *params)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D and card["classes"] == C
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = normalize(X_bytes)

    n = X.shape[0]
    val_n = int(n * VAL_SPLIT)
    train_n = n - val_n
    X_train, y_train = X[:train_n], y[:train_n]
    X_val, y_val = X[train_n:], y[train_n:]

    rng = np.random.default_rng(SEED)
    params = init_params(rng)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    best_val = -1.0
    best_params = None
    best_epoch = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, gap, relu = forward(xb, *params)
            loss, grad_logits = loss_grad(logits, yb)
            grads = backward(xb, gap, relu, grad_logits, *params)
            t = epoch * (train_n // BATCH) + s // BATCH + 1
            params, m, v = adam_step(params, grads, m, v, t, LR)

        val_acc = evaluate(X_val, y_val, params)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch

    # Retrain on full data for best_epoch epochs
    params = init_params(rng)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, gap, relu = forward(xb, *params)
            loss, grad_logits = loss_grad(logits, yb)
            grads = backward(xb, gap, relu, grad_logits, *params)
            t = epoch * (n // BATCH) + s // BATCH + 1
            params, m, v = adam_step(params, grads, m, v, t, LR)

    conv_w, conv_b, lin_w, lin_b = params
    # Write weights.bin: magic, D, F, K, C, then arrays in order
    magic = 0x414E4F43  # 'ANOC'
    out = struct.pack("<5i", magic, D, F, K, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (D != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20
        + (size_t)F * K * 4
        + (size_t)F * 4
        + (size_t)C * F * 4
        + (size_t)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *lin_w  = p; p += C * F;
    const float *lin_b  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64];
    float conv_out[64][8];
    float gap[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int t = 0; t < D; t++) xf[t] = (xi[t] - 127.5f) / 127.5f;

        // convolution with zero padding (same)
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < D; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < D) sum += xf[idx] * conv_w[f * K + kk];
                }
                conv_out[t][f] = sum > 0 ? sum : 0; // ReLU
            }
        }
        // global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0;
            for (int t = 0; t < D; t++) s += conv_out[t][f];
            gap[f] = s / D;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float s = lin_b[c];
            for (int f = 0; f < F; f++) s += gap[f] * lin_w[c * F + f];
            logits[c] = s;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```