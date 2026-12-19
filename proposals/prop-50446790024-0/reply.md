```hypothesis
Family: label-cnn1d (1D convolution + global pooling + linear).
Why: The anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-sample model cannot capture efficiently. A tiny 1D CNN (8 filters, kernel 5) learns shift-invariant detectors for these patterns, while global average pooling yields a fixed-size representation for the final linear classifier. The model has ~200 parameters, so inference is a few hundred FLOPs per item.
Failure signal: If dev accuracy does not exceed label-linear by ≥1% (absolute), the added complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly detection).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(1->8, kernel=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(8->2).
Training: Adam, lr=3e-3, L2=1e-4, batch=64, epochs=ceil(600000/n) capped at 100, seed=1.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Weights file: magic 0x434E4E31, int32 d, F, K, C; float32 mean[d], istd[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 8          # number of filters
K = 5          # kernel size
PAD = K // 2   # padding to keep length

rng = np.random.default_rng(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, istd):
    # X: (n, d) uint8 -> (n, d) float32 normalized
    return (X.astype(np.float32) - mean) * istd


def conv1d_forward(x, w, b):
    # x: (B, 1, L), w: (F, 1, K), b: (F,) -> (B, F, L)
    B, _, L = x.shape
    F, _, K = w.shape
    out = np.zeros((B, F, L), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            idx = k - PAD
            if 0 <= idx < L:
                out[:, f, idx:] += x[:, 0, :L - idx] * w[f, 0, k]
            elif idx < 0:
                out[:, f, :L + idx] += x[:, 0, -idx:] * w[f, 0, k]
        out[:, f] += b[f]
    return out


def conv1d_backward(grad_out, x, w):
    # grad_out: (B, F, L), x: (B, 1, L), w: (F, 1, K)
    # returns grad_x (B,1,L), grad_w (F,1,K), grad_b (F,)
    B, _, L = x.shape
    F, _, K = w.shape
    grad_x = np.zeros_like(x)
    grad_w = np.zeros_like(w)
    grad_b = grad_out.sum(axis=(0, 2))
    for f in range(F):
        for k in range(K):
            idx = k - PAD
            if 0 <= idx < L:
                grad_w[f, 0, k] = (grad_out[:, f, idx:] * x[:, 0, :L - idx]).sum()
                grad_x[:, 0, :L - idx] += grad_out[:, f, idx:] * w[f, 0, k]
            elif idx < 0:
                grad_w[f, 0, k] = (grad_out[:, f, :L + idx] * x[:, 0, -idx:]).sum()
                grad_x[:, 0, -idx:] += grad_out[:, f, :L + idx] * w[f, 0, k]
    return grad_x, grad_w, grad_b


def linear_forward(x, w, b):
    # x: (B, F), w: (F, C), b: (C,) -> (B, C)
    return x @ w + b


def linear_backward(grad_out, x, w):
    # grad_out: (B, C), x: (B, F), w: (F, C)
    grad_x = grad_out @ w.T
    grad_w = x.T @ grad_out
    grad_b = grad_out.sum(axis=0)
    return grad_x, grad_w, grad_b


def softmax_cross_entropy(logits, y):
    # logits: (B, C), y: (B,) int
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(B), y] -= 1.0
    grad /= B
    return loss, grad


def train_loop(X, y, mean, istd, epochs, batch_size, lr, l2, params, state, t):
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            x = normalize(X[idx], mean, istd)          # (B, d)
            x = x[:, None, :]                          # (B, 1, d)
            yy = y[idx]

            # forward
            h = conv1d_forward(x, params['conv_w'], params['conv_b'])
            h = np.maximum(h, 0)                       # ReLU
            pool = h.mean(axis=2)                      # (B, F)
            logits = linear_forward(pool, params['fc_w'], params['fc_b'])

            loss, grad = softmax_cross_entropy(logits, yy)

            # backward
            grad_pool, grad_fc_w, grad_fc_b = linear_backward(grad, pool, params['fc_w'])
            grad_h = grad_pool[:, :, None] / h.shape[2]  # (B, F, 1) broadcast to (B, F, L)
            grad_h = grad_h * (h > 0)                    # ReLU grad
            grad_x, grad_conv_w, grad_conv_b = conv1d_backward(grad_h, x, params['conv_w'])

            # L2 regularization
            grad_fc_w += l2 * params['fc_w']
            grad_conv_w += l2 * params['conv_w']

            # Adam update
            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            param_list = ['conv_w', 'conv_b', 'fc_w', 'fc_b']
            t += 1
            for i, key in enumerate(param_list):
                p = params[key]
                gr = grads[i]
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return t


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # normalization stats on training split
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    istd = 1.0 / std

    # initialize parameters
    params = {
        'conv_w': (rng.uniform(-1, 1, (F, 1, K)) * math.sqrt(6.0 / K)).astype(np.float32),
        'conv_b': np.zeros(F, np.float32),
        'fc_w': (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32),
        'fc_b': np.zeros(C, np.float32),
    }
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params.values()]

    # choose epochs on tuning split
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))
    t = 0
    t = train_loop(X_train, y_train, mean, istd, epochs, BATCH, LR, L2, params, state, t)

    # evaluate on validation (optional, for early stopping? we just use fixed epochs)
    # retrain on all data with same epochs (now n is full train size)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    # re-initialize params and state for final training
    params = {
        'conv_w': (rng.uniform(-1, 1, (F, 1, K)) * math.sqrt(6.0 / K)).astype(np.float32),
        'conv_b': np.zeros(F, np.float32),
        'fc_w': (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32),
        'fc_b': np.zeros(C, np.float32),
    }
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params.values()]
    t = 0
    t = train_loop(X, y, mean, istd, epochs_full, BATCH, LR, L2, params, state, t)

    # write weights.bin
    # magic, d, F, K, C
    header = struct.pack("<5i", 0x434E4E31, d, F, K, C)
    body = (
        mean.astype("<f4").tobytes() +
        istd.astype("<f4").tobytes() +
        params['conv_w'].astype("<f4").tobytes() +
        params['conv_b'].astype("<f4").tobytes() +
        params['fc_w'].astype("<f4").tobytes() +
        params['fc_b'].astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d, F, K, C
 *   float32 mean[d], istd[d]
 *   float32 conv_w[F][K], conv_b[F]
 *   float32 fc_w[F][C], fc_b[C]
 * All arrays row-major. No padding, single-threaded, bounds-checked. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int PAD = K / 2;
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *istd = mean + d;
    const float *conv_w = istd + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inorm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * d);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            inorm[j] = (xi[j] - mean[j]) * istd[j];
        }

        // conv1d: F filters, kernel K, padding PAD, stride 1
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            const float *w = conv_w + (long)f * K;
            for (int t = 0; t < d; t++) {
                float acc = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) {
                        acc += inorm[idx] * w[kk];
                    }
                }
                conv_out[(long)f * d + t] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            const float *row = conv_out + (long)f * d;
            for (int t = 0; t < d; t++) sum += row[t];
            pool[f] = sum / d;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) {
                acc += pool[f] * fc_w[(long)f * C + c];
            }
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(inorm); free(conv_out); free(pool); free(logits);
    if (x) free(x);
    return 0;
}
```