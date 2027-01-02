```hypothesis
Family: label-cnn1d — a tiny 1D CNN with 8 filters (kernel 3), ReLU, global max-pooling, and a linear head.
Why: anomalies are local (spike, level shift, frequency change) and translation-invariant; a small convolutional layer captures them with far fewer parameters than a full MLP. The model has ~150 params, so inference is ~200 multiply-adds/item (comparable to label-linear) but should achieve higher accuracy on this temporal task.
Failure: if dev accuracy does not exceed label-linear by ≥0.5% or inference cost per item exceeds label-linear by >20%.
```
```python
"""label-cnn1d: 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score normalization -> Conv1d(8 filters, kernel=3, padding=1) -> ReLU -> GlobalMaxPool -> Linear(2) -> logits.
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs up to 100 with early stopping on last 20% tuning split, then retrain on all data.
Weights format (little-endian):
  magic(0x434E4E31), d, num_filters, kernel_size, C (int32 each)
  mean[d], std[d] (float32)
  conv_w[num_filters*kernel_size], conv_b[num_filters] (float32)
  lin_w[num_filters*C], lin_b[C] (float32)
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS, PATIENCE = 1e-3, 1e-4, 64, 100, 5
NUM_FILTERS, KERNEL_SIZE = 8, 3
PADDING = 1  # keep length 64


def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    return (X - mean) / std


def conv1d_forward(x, w, b):  # x: (n, d), w: (f, k), b: (f,) -> (n, d, f)
    n, d = x.shape
    f, k = w.shape
    pad = PADDING
    x_pad = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    out = np.zeros((n, d, f), dtype=np.float32)
    for i in range(d):
        window = x_pad[:, i:i + k]  # (n, k)
        out[:, i, :] = window @ w.T + b  # (n, f)
    return out


def global_max_pool(x):  # x: (n, d, f) -> (n, f)
    return np.max(x, axis=1)


def linear_forward(x, w, b):  # x: (n, f), w: (f, C), b: (C,) -> (n, C)
    return x @ w + b


def softmax_cross_entropy_grad(logits, y):  # logits: (n, C), y: (n,) -> grad: (n, C)
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # split: last 20% for tuning
    split = int(0.8 * n)
    idx = np.arange(n)
    train_idx, tune_idx = idx[:split], idx[split:]

    # per-position statistics on training split only
    X_train_raw = X_bytes[train_idx].astype(np.float64)
    mean = X_train_raw.mean(axis=0)
    std = X_train_raw.std(axis=0)
    std[std == 0] = 1.0

    # normalize all data
    X_norm = (X_bytes.astype(np.float64) - mean) / std
    X_train = X_norm[train_idx].astype(np.float32)
    y_train = y[train_idx]
    X_tune = X_norm[tune_idx].astype(np.float32)
    y_tune = y[tune_idx]

    rng = np.random.default_rng(SEED)

    # initialize parameters
    f, k = NUM_FILTERS, KERNEL_SIZE
    conv_w = (rng.uniform(-1, 1, (f, k)) * math.sqrt(6.0 / k)).astype(np.float32)
    conv_b = np.zeros(f, np.float32)
    lin_w = (rng.uniform(-1, 1, (f, C)) * math.sqrt(6.0 / f)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X):
        h = conv1d_forward(X, conv_w, conv_b)
        h = np.maximum(h, 0)
        h = global_max_pool(h)
        logits = linear_forward(h, lin_w, lin_b)
        return logits, h

    def loss_and_grad(X, y):
        logits, h = forward(X)
        n = X.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
        grad_logits = probs.copy()
        grad_logits[np.arange(n), y] -= 1.0
        grad_logits /= n

        # linear grad
        grad_lin_w = h.T @ grad_logits + L2 * lin_w
        grad_lin_b = grad_logits.sum(axis=0)
        grad_h = grad_logits @ lin_w.T

        # max pool grad: pass gradient only to max positions
        # h came from global_max_pool(relu(conv_out))
        # we need conv_out to know max positions; recompute or store
        conv_out = conv1d_forward(X, conv_w, conv_b)
        relu_out = np.maximum(conv_out, 0)
        # max pool indices per sample per filter
        max_idx = np.argmax(relu_out, axis=1)  # (n, f)
        grad_relu = np.zeros_like(relu_out)
        for i in range(n):
            for j in range(f):
                grad_relu[i, max_idx[i, j], j] = grad_h[i, j]
        # ReLU grad
        grad_conv_out = grad_relu * (conv_out > 0)

        # conv grad
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        pad = PADDING
        X_pad = np.pad(X, ((0, 0), (pad, pad)), mode='constant')
        for i in range(d):
            window = X_pad[:, i:i + k]  # (n, k)
            grad_conv_w += grad_conv_out[:, i, :].T @ window  # (f, k)
            grad_conv_b += grad_conv_out[:, i, :].sum(axis=0)
        grad_conv_w += L2 * conv_w

        return loss, [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

    def evaluate(X, y):
        logits, _ = forward(X)
        pred = logits.argmax(axis=1)
        return (pred == y).mean()

    # training on train split with early stopping on tune split
    best_acc, best_epoch, best_params = 0, 0, None
    t = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_train[idx], y_train[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # evaluate on tune
        acc = evaluate(X_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break

    # retrain on all data for best_epoch epochs
    if best_params is not None:
        conv_w, conv_b, lin_w, lin_b = best_params
    else:
        # fallback: use current params
        pass

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    X_all = X_norm.astype(np.float32)
    y_all = y
    for epoch in range(best_epoch):
        order = rng.permutation(len(X_all))
        for s in range(0, len(X_all), BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_all[idx], y_all[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    conv_w, conv_b, lin_w, lin_b = params
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format as written by train.py. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], f = hd[2], k = hd[3], C = hd[4];
    if (d != 64 || f != 8 || k != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + f * k;
    const float *lin_w = conv_b + f;
    const float *lin_b = lin_w + f * C;

    // validate total size
    long expected = 20 + (long)d * 4 * 2 + (long)f * k * 4 + (long)f * 4 + (long)f * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * f * sizeof(float));
    float *relu_out = malloc(d * f * sizeof(float));
    float *pool_out = malloc(f * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            in_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding=1
        for (int fi = 0; fi < f; fi++) {
            conv_b[fi]; // bias added later
            for (int p = 0; p < d; p++) {
                float sum = conv_b[fi];
                for (int kk = 0; kk < k; kk++) {
                    int idx = p + kk - 1; // padding 1
                    if (idx >= 0 && idx < d) {
                        sum += in_norm[idx] * conv_w[fi * k + kk];
                    }
                }
                conv_out[p * f + fi] = sum;
            }
        }

        // ReLU and global max pool
        for (int fi = 0; fi < f; fi++) pool_out[fi] = -1e30f;
        for (int p = 0; p < d; p++) {
            for (int fi = 0; fi < f; fi++) {
                float v = conv_out[p * f + fi];
                relu_out[p * f + fi] = v > 0 ? v : 0;
                if (relu_out[p * f + fi] > pool_out[fi]) pool_out[fi] = relu_out[p * f + fi];
            }
        }

        // linear
        for (int c = 0; c < C; c++) {
            logits[c] = lin_b[c];
            for (int fi = 0; fi < f; fi++) {
                logits[c] += pool_out[fi] * lin_w[fi * C + c];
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