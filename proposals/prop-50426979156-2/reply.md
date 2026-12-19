```hypothesis
A tiny 1D CNN (label-conv1d) with per-position input normalization, kernel size 3, 16 channels, ReLU, global average pooling, and a 2-class linear head will capture local temporal patterns (spikes, frequency changes) that the linear model misses, improving accuracy on anomaly detection. The model has ~200 parameters, trains in seconds, and inference is a few thousand FLOPs. If dev accuracy doesn't exceed label-linear by at least 1%, the temporal modeling isn't helping.
```
```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Per-position z-score normalization, conv1d(kernel=3, channels=16), ReLU, global avg pool, linear(2).
Hyperparameters tuned on last 20% of train (validation), then retrained on all train.
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)

# Hyperparameter search space (tuned on validation split)
KERNEL_SIZES = [3, 5]
CHANNELS_LIST = [8, 16, 32]
LRS = [1e-2, 3e-3, 1e-3]
EPOCHS_BASE = 50
BATCH = 64
L2 = 1e-4
VALID_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize_per_pos(X, mean=None, std=None):
    """X: (n, d) uint8 -> (n, d) float32 normalized per position."""
    Xf = X.astype(np.float32)
    if mean is None:
        mean = Xf.mean(axis=0)
        std = Xf.std(axis=0) + 1e-6
    return (Xf - mean) / std, mean, std


def conv1d_forward(x, w, b):
    """x: (n, d), w: (c_out, k), b: (c_out,) -> (n, d-k+1, c_out) valid conv."""
    n, d = x.shape
    c_out, k = w.shape
    d_out = d - k + 1
    out = np.zeros((n, d_out, c_out), dtype=np.float32)
    for i in range(d_out):
        out[:, i, :] = x[:, i:i+k] @ w.T + b
    return out


def conv1d_backward(dout, x, w):
    """dout: (n, d_out, c_out), x: (n, d), w: (c_out, k) -> dx, dw, db."""
    n, d = x.shape
    c_out, k = w.shape
    d_out = d - k + 1
    dx = np.zeros_like(x)
    dw = np.zeros_like(w)
    db = np.zeros(c_out, dtype=np.float32)
    for i in range(d_out):
        xi = x[:, i:i+k]  # (n, k)
        doi = dout[:, i, :]  # (n, c_out)
        dw += doi.T @ xi
        db += doi.sum(axis=0)
        dx[:, i:i+k] += doi @ w
    return dx, dw, db


def train_conv(X, y, kernel_size, channels, lr, epochs, rng):
    n, d = X.shape
    c_out = channels
    k = kernel_size
    d_out = d - k + 1
    C = 2

    # He init
    w = (rng.normal(0, math.sqrt(2.0 / k), (c_out, k))).astype(np.float32)
    b = np.zeros(c_out, np.float32)
    w2 = (rng.normal(0, math.sqrt(2.0 / c_out), (c_out, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    # Adam state
    params = [w, b, w2, b2]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]  # (b, d)
            yy = y[idx]  # (b,)

            # Forward
            h = conv1d_forward(x, w, b)  # (b, d_out, c_out)
            h_relu = np.maximum(h, 0)
            pool = h_relu.mean(axis=1)  # (b, c_out)
            logits = pool @ w2 + b2  # (b, C)

            # Softmax cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(yy)  # (b, C)

            # Backward
            # dlogits = probs
            # dw2 = pool.T @ dlogits + L2 * w2
            # db2 = dlogits.sum(0)
            # dpool = dlogits @ w2.T
            # dh_relu = dpool[:, None, :] / d_out  # (b, 1, c_out) broadcast
            # dh = dh_relu * (h > 0)
            # dx, dw, db = conv1d_backward(dh, x, w)
            # dw += L2 * w

            dlogits = probs.astype(np.float32)
            dw2 = pool.T @ dlogits + L2 * w2
            db2 = dlogits.sum(axis=0)
            dpool = dlogits @ w2.T
            dh_relu = dpool[:, None, :] / d_out
            dh = dh_relu * (h > 0)
            dx, dw, db = conv1d_backward(dh, x, w)
            dw += L2 * w

            grads = [dw, db, dw2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                ms[i] = beta1 * ms[i] + (1 - beta1) * gr
                vs[i] = beta2 * vs[i] + (1 - beta2) * (gr * gr)
                m_hat = ms[i] / (1 - beta1 ** t)
                v_hat = vs[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return w, b, w2, b2


def eval_acc(X, y, w, b, w2, b2):
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        x = X[s:s+BATCH]
        yy = y[s:s+BATCH]
        h = conv1d_forward(x, w, b)
        h_relu = np.maximum(h, 0)
        pool = h_relu.mean(axis=1)
        logits = pool @ w2 + b2
        pred = logits.argmax(axis=1)
        correct += (pred == yy).sum()
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    assert d == 64

    n = len(X_bytes)
    val_n = int(n * VALID_FRAC)
    train_n = n - val_n

    # Split: first 80% train, last 20% val (card order)
    X_train, X_val = X_bytes[:train_n], X_bytes[train_n:]
    y_train, y_val = y[:train_n], y[train_n:]

    # Normalize per position on training set
    X_train_n, mean, std = normalize_per_pos(X_train)
    X_val_n, _, _ = normalize_per_pos(X_val, mean, std)

    # Hyperparameter search
    best_acc = -1
    best_cfg = None
    best_params = None

    for kernel_size in KERNEL_SIZES:
        for channels in CHANNELS_LIST:
            for lr in LRS:
                rng = np.random.default_rng(SEED + kernel_size * 100 + channels * 10 + int(lr * 10000))
                w, b, w2, b2 = train_conv(X_train_n, y_train, kernel_size, channels, lr, EPOCHS_BASE, rng)
                acc = eval_acc(X_val_n, y_val, w, b, w2, b2)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (kernel_size, channels, lr)
                    best_params = (w, b, w2, b2)

    print(f"Best val acc: {best_acc:.4f} cfg: {best_cfg}", file=sys.stderr)

    # Retrain on all data with best config
    kernel_size, channels, lr = best_cfg
    X_all_n, mean, std = normalize_per_pos(X_bytes)
    rng = np.random.default_rng(SEED + 999)  # fixed seed for final
    w, b, w2, b2 = train_conv(X_all_n, y, kernel_size, channels, lr, EPOCHS_BASE * 2, rng)

    # Export weights
    # Magic: 0x434F4E56 ('CONV')
    # int32: magic, d, kernel_size, channels, C
    # float32: mean[d], std[d], w[channels][kernel_size], b[channels], w2[channels][C], b2[C]
    magic = 0x434F4E56
    C = 2
    header = struct.pack("<5i", magic, d, kernel_size, channels, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        w.astype("<f4").tobytes() +
        b.astype("<f4").tobytes() +
        w2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Tiny 1D CNN: per-position norm, conv1d(kernel=3, channels=16), ReLU, global avg pool, linear(2).
 * Output: one byte per record (class 0 or 1). */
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
    int d = hd[1], kernel_size = hd[2], channels = hd[3], C = hd[4];
    if (d != 64 || C != 2 || kernel_size < 1 || kernel_size > d || channels < 1 || channels > 64) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    int d_out = d - kernel_size + 1;
    long expected = 20L + (long)d * 2 * 4 + (long)channels * kernel_size * 4 + (long)channels * 4 +
                    (long)channels * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *w = std + d;
    const float *b = w + (long)channels * kernel_size;
    const float *w2 = b + channels;
    const float *b2 = w2 + (long)channels * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d_out * channels);
    float *pool = malloc(sizeof(float) * channels);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Per-position normalization
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D valid
        for (int c = 0; c < channels; c++) {
            const float *wc = w + c * kernel_size;
            float bc = b[c];
            for (int p = 0; p < d_out; p++) {
                float sum = bc;
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += x_norm[p + kk] * wc[kk];
                }
                conv_out[p * channels + c] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pool
        for (int c = 0; c < channels; c++) {
            float sum = 0.0f;
            for (int p = 0; p < d_out; p++) {
                sum += conv_out[p * channels + c];
            }
            pool[c] = sum / d_out;
        }

        // Linear head
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < channels; u++) {
                sum += pool[u] * w2[u * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```