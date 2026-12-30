```hypothesis
We propose a 1D convolutional network (label-conv1d) with kernel size 3, 8 filters, global max pooling, and a linear classifier. This captures local temporal patterns (spikes, level shifts, frequency changes) better than the per-position linear model. If dev accuracy does not exceed label-linear by at least 1%, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 12345


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize_per_position(X):
    n, d = X.shape
    means = np.zeros(d, dtype=np.float32)
    stds = np.zeros(d, dtype=np.float32)
    for j in range(d):
        vals = X[:, j].astype(np.float32)
        means[j] = vals.mean()
        std = vals.std()
        stds[j] = std if std > 1e-6 else 1.0
    return means, stds


def apply_normalize(X, means, stds):
    n, d = X.shape
    out = np.empty((n, d), dtype=np.float32)
    for j in range(d):
        out[:, j] = (X[:, j].astype(np.float32) - means[j]) / stds[j]
    return out


def conv1d_forward(X, W, b):
    n, d = X.shape
    H, k = W.shape
    pad = k // 2
    X_pad = np.pad(X, ((0, 0), (pad, pad)), mode='constant', constant_values=0)
    out = np.empty((n, d, H), dtype=np.float32)
    for i in range(d):
        window = X_pad[:, i:i + k]
        out[:, i, :] = window @ W.T + b
    return out


def max_pool_forward(X):
    return np.max(X, axis=1)


def linear_forward(X, W, b):
    return X @ W + b


def softmax_cross_entropy(logits, y):
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad


def accuracy(logits, y):
    pred = np.argmax(logits, axis=1)
    return (pred == y).mean()


def train_model(X_train, y_train, X_val, y_val, H, k, lr, epochs, batch):
    n, d = X_train.shape
    rng = np.random.default_rng(SEED)
    W_conv = rng.uniform(-1, 1, (H, k)).astype(np.float32) * math.sqrt(6.0 / k)
    b_conv = np.zeros(H, dtype=np.float32)
    W_lin = rng.uniform(-1, 1, (H, 2)).astype(np.float32) * math.sqrt(6.0 / H)
    b_lin = np.zeros(2, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    best_val_acc = 0
    best_params = None

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            x_batch = X_train[idx]
            y_batch = y_train[idx]

            conv_out = conv1d_forward(x_batch, W_conv, b_conv)
            relu_out = np.maximum(conv_out, 0)
            pool_out = max_pool_forward(relu_out)
            logits = linear_forward(pool_out, W_lin, b_lin)

            loss, grad_logits = softmax_cross_entropy(logits, y_batch)

            grad_W_lin = pool_out.T @ grad_logits
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_lin.T

            max_indices = np.argmax(relu_out, axis=1)
            grad_relu = np.zeros_like(relu_out)
            for i in range(grad_pool.shape[0]):
                for h in range(H):
                    grad_relu[i, max_indices[i, h], h] = grad_pool[i, h]

            grad_conv = grad_relu * (conv_out > 0)

            b = grad_conv.shape[0]
            pad = k // 2
            x_pad = np.pad(x_batch, ((0, 0), (pad, pad)), mode='constant', constant_values=0)
            grad_W_conv = np.zeros((H, k), dtype=np.float32)
            grad_b_conv = np.zeros(H, dtype=np.float32)
            for i in range(d):
                window = x_pad[:, i:i + k]
                grad_W_conv += grad_conv[:, i, :].T @ window
            grad_b_conv = grad_conv.sum(axis=(0, 1))

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        conv_out = conv1d_forward(X_val, W_conv, b_conv)
        relu_out = np.maximum(conv_out, 0)
        pool_out = max_pool_forward(relu_out)
        logits = linear_forward(pool_out, W_lin, b_lin)
        val_acc = accuracy(logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    if best_params is not None:
        for i in range(len(params)):
            params[i][:] = best_params[i]

    return params, best_val_acc


def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    X_bytes = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)

    n = X_bytes.shape[0]
    split = int(n * 0.8)
    X_train, X_val = X_bytes[:split], X_bytes[split:]
    y_train, y_val = y[:split], y[split:]

    means, stds = normalize_per_position(X_train)
    X_train_norm = apply_normalize(X_train, means, stds)
    X_val_norm = apply_normalize(X_val, means, stds)

    grid = [
        {"H": 4, "k": 3, "lr": 0.01, "epochs": 30, "batch": 64},
        {"H": 8, "k": 3, "lr": 0.01, "epochs": 30, "batch": 64},
        {"H": 16, "k": 3, "lr": 0.01, "epochs": 30, "batch": 64},
        {"H": 8, "k": 3, "lr": 0.003, "epochs": 50, "batch": 64},
        {"H": 8, "k": 5, "lr": 0.01, "epochs": 30, "batch": 64},
    ]

    best_acc = -1
    best_hp = None
    best_params = None

    for hp in grid:
        print(f"Trying {hp}", file=sys.stderr)
        params, val_acc = train_model(X_train_norm, y_train, X_val_norm, y_val, **hp)
        print(f"  val_acc={val_acc:.4f}", file=sys.stderr)
        if val_acc > best_acc:
            best_acc = val_acc
            best_hp = hp
            best_params = params

    print(f"Best hyperparams: {best_hp}, val_acc={best_acc:.4f}", file=sys.stderr)

    means_full, stds_full = normalize_per_position(X_bytes)
    X_full_norm = apply_normalize(X_bytes, means_full, stds_full)
    final_params, _ = train_model(X_full_norm, y, X_full_norm, y, **best_hp)

    W_conv, b_conv, W_lin, b_lin = final_params
    H, k = W_conv.shape
    d = X_bytes.shape[1]
    C = 2

    magic = 0x434F4E56
    out = bytearray()
    out += struct.pack("<5i", magic, d, H, C, k)
    out += means_full.astype("<f4").tobytes()
    out += stds_full.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()

    open(weights_out, "wb").write(out)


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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], k = hd[4];
    if (C < 1 || C > 256 || d != 64 || k % 2 == 0 || k < 1) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 20
        + 4L * d
        + 4L * d
        + 4L * H * k
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *means = (const float *)(hd + 5);
    const float *stds = means + d;
    const float *W_conv = stds + d;
    const float *b_conv = W_conv + (long)H * k;
    const float *W_lin = b_conv + H;
    const float *b_lin = W_lin + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int pad = k / 2;

    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * H);
    float *pool_out = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - means[j]) / stds[j];
        }

        for (int h = 0; h < H; h++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[h];
                for (int ki = 0; ki < k; ki++) {
                    int pos = t + ki - pad;
                    if (pos >= 0 && pos < d) {
                        sum += norm[pos] * W_conv[h * k + ki];
                    }
                }
                conv_out[t * H + h] = sum > 0.0f ? sum : 0.0f;
            }
        }

        for (int h = 0; h < H; h++) {
            float mx = conv_out[h];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * H + h];
                if (v > mx) mx = v;
            }
            pool_out[h] = mx;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int h = 0; h < H; h++) {
                sum += pool_out[h] * W_lin[h * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```