```hypothesis
The label-conv1d family uses a tiny 1D convolution (kernel=3, 16 filters) with global max-pooling and a linear head. It should capture local temporal patterns (spikes, level shifts, frequency changes) that per-position linear models miss, while staying extremely fast at inference (~3k multiply-adds per window). If it fails to beat label-linear on dev accuracy, the anomalies may not be sufficiently local or the model capacity is still too low.
```

```python
"""label-conv1d: tiny 1D conv + max-pool + linear for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weight format (little-endian):
  int32 magic=0x434F4E56, d, k, C_out, num_classes
  float32 mean[d], std[d]
  float32 conv_weight[C_out*k], conv_bias[C_out]
  float32 linear_weight[num_classes*C_out], linear_bias[num_classes]"""
import json, math, struct, sys

import numpy as np

SEED = 1
KERNEL = 3
C_OUT = 16
BATCH = 64
LR_CANDIDATES = [1e-3, 3e-3, 1e-2]
EPOCHS_TUNE = 15
EPOCHS_FULL = 30
L2 = 1e-4
VAL_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad, probs


def forward(x, mean, std, conv_w, conv_b, lin_w, lin_b):
    # x: (B, d) uint8
    x = (x.astype(np.float32) - mean) / std          # (B, d)
    B, d = x.shape
    # conv
    conv_out = np.zeros((B, d - KERNEL + 1, C_OUT), np.float32)
    for c in range(C_OUT):
        w = conv_w[c * KERNEL:(c + 1) * KERNEL]
        for p in range(d - KERNEL + 1):
            conv_out[:, p, c] = x[:, p:p + KERNEL] @ w + conv_b[c]
    # relu
    relu_out = np.maximum(conv_out, 0)
    # max pool
    pool_out = relu_out.max(axis=1)                  # (B, C_OUT)
    # linear
    logits = pool_out @ lin_w.T + lin_b              # (B, 2)
    return logits, pool_out, relu_out, conv_out, x


def backward(dlogits, pool_out, relu_out, conv_out, x, conv_w, lin_w):
    B, C_out = pool_out.shape
    d, _ = x.shape
    # linear grad
    dlin_w = dlogits.T @ pool_out                     # (2, C_out)
    dlin_b = dlogits.sum(axis=0)                      # (2,)
    dpool = dlogits @ lin_w                           # (B, C_out)
    # max pool grad
    drelu = np.zeros_like(relu_out)
    max_pos = relu_out.argmax(axis=1)                 # (B, C_out)
    for b in range(B):
        for c in range(C_out):
            drelu[b, max_pos[b, c], c] = dpool[b, c]
    # relu grad
    dconv = drelu * (conv_out > 0)
    # conv grad
    dconv_w = np.zeros_like(conv_w)
    dconv_b = np.zeros_like(conv_b)
    dx = np.zeros_like(x)
    for c in range(C_OUT):
        w = conv_w[c * KERNEL:(c + 1) * KERNEL]
        for p in range(d - KERNEL + 1):
            grad = dconv[:, p, c]                     # (B,)
            dconv_w[c * KERNEL:(c + 1) * KERNEL] += x[:, p:p + KERNEL].T @ grad
            dconv_b[c] += grad.sum()
            dx[:, p:p + KERNEL] += np.outer(grad, w)
    # input grad (not used further, but needed for mean/std if we backprop them; we don't)
    return dconv_w, dconv_b, dlin_w, dlin_b, dx


def evaluate(X, y, mean, std, conv_w, conv_b, lin_w, lin_b):
    logits, _, _, _, _ = forward(X, mean, std, conv_w, conv_b, lin_w, lin_b)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def train_split(X, y, mean, std, lr, epochs, rng):
    n = len(X)
    # init
    conv_w = (rng.uniform(-1, 1, (C_OUT, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(C_OUT, np.float32)
    lin_w = (rng.uniform(-1, 1, (2, C_OUT)) * math.sqrt(6.0 / C_OUT)).astype(np.float32)
    lin_b = np.zeros(2, np.float32)
    params = [conv_w.ravel(), conv_b, lin_w.ravel(), lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, pool_out, relu_out, conv_out, x_norm = forward(xb, mean, std, conv_w, conv_b, lin_w, lin_b)
            loss, dlogits, _ = softmax_cross_entropy(logits, yb)
            dconv_w, dconv_b, dlin_w, dlin_b, _ = backward(dlogits, pool_out, relu_out, conv_out, x_norm, conv_w, lin_w)
            # L2
            dconv_w += L2 * conv_w.ravel()
            dlin_w += L2 * lin_w.ravel()
            grads = [dconv_w, dconv_b, dlin_w, dlin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            # reshape back
            conv_w = params[0].reshape(C_OUT, KERNEL)
            conv_b = params[1]
            lin_w = params[2].reshape(2, C_OUT)
            lin_b = params[3]
    return conv_w, conv_b, lin_w, lin_b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    assert d == 64 and card["classes"] == 2

    rng = np.random.default_rng(SEED)
    # per-position normalization stats on full train (used for both tune and final)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    # split for tuning (last 20% by file order)
    n = len(X)
    split = n - n // 5
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # hyperparameter search on validation
    best_lr, best_acc = LR_CANDIDATES[0], -1.0
    for lr in LR_CANDIDATES:
        conv_w, conv_b, lin_w, lin_b = train_split(X_tr, y_tr, mean, std, lr, EPOCHS_TUNE, rng)
        acc = evaluate(X_val, y_val, mean, std, conv_w, conv_b, lin_w, lin_b)
        if acc > best_acc:
            best_acc, best_lr = acc, lr

    # final training on all data with best lr
    conv_w, conv_b, lin_w, lin_b = train_split(X, y, mean, std, best_lr, EPOCHS_FULL, rng)

    # pack weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, KERNEL, C_OUT, 2)
    body = (mean.tobytes() + std.tobytes() +
            conv_w.ravel().astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_w.ravel().astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C_out = hd[3], num_classes = hd[4];
    if (d != 64 || k != 3 || C_out != 16 || num_classes != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)C_out * k + C_out + (long)num_classes * C_out + num_classes);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)C_out * k;
    const float *lin_w  = conv_b + C_out;
    const float *lin_b  = lin_w + (long)num_classes * C_out;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_norm[64];
    float conv_out[62][16];
    float pool_out[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        /* normalize */
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mean[j]) / std[j];
        /* conv + relu */
        for (int c = 0; c < C_out; c++) {
            const float *w = conv_w + c * k;
            float b = conv_b[c];
            for (int p = 0; p <= d - k; p++) {
                float sum = b;
                for (int kk = 0; kk < k; kk++) sum += x_norm[p + kk] * w[kk];
                conv_out[p][c] = sum > 0 ? sum : 0;
            }
        }
        /* max pool */
        for (int c = 0; c < C_out; c++) {
            float m = conv_out[0][c];
            for (int p = 1; p <= d - k; p++) if (conv_out[p][c] > m) m = conv_out[p][c];
            pool_out[c] = m;
        }
        /* linear */
        for (int cl = 0; cl < num_classes; cl++) {
            float sum = lin_b[cl];
            const float *w = lin_w + cl * C_out;
            for (int c = 0; c < C_out; c++) sum += pool_out[c] * w[c];
            logits[cl] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```