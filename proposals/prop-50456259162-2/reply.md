```hypothesis
Family: label-cnn1d (1D convolution + global max pooling).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) in 64-sample sequences. A small 1D CNN with a few filters can detect these patterns better than per-byte logistic regression, while adding only a few hundred multiply-adds per item.  
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5% (absolute), the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position z-score normalization -> Conv1D (kernel=3, 16 filters, padding=same, ReLU)
-> Global max pooling over time -> Dense (16 -> 2). Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E4E31, d, K, F, C; float32 mean[d], std[d], conv_w[K*F], conv_b[F], dense_w[F*C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
KERNEL = 3
FILTERS = 16
VALID_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    return (X - mean) / std


def conv1d_forward(x, W, b):  # x: (n, d), W: (K, F), b: (F,) -> (n, d, F)
    n, d = x.shape
    K, F = W.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    out = np.zeros((n, d, F), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:, :, f] += xp[:, k:k + d] * W[k, f]
        out[:, :, f] += b[f]
    return np.maximum(out, 0)  # ReLU


def pool_forward(x):  # x: (n, d, F) -> (n, F)
    return x.max(axis=1)


def dense_forward(x, W, b):  # x: (n, F), W: (F, C), b: (C,) -> (n, C)
    return x @ W + b


def softmax_cross_entropy_grad(logits, y):  # logits: (n, C), y: (n,)
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n  # gradient w.r.t logits


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    # per-position mean/std on full training set (used for final model)
    mean_full = X_bytes.mean(axis=0).astype(np.float32)
    std_full = X_bytes.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0

    # split for validation (last 20%)
    val_start = int(n * (1 - VALID_FRAC))
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)

    # hyperparameter search (very small grid)
    best_acc = -1
    best_params = None
    for lr in [1e-3, 3e-3]:
        for F in [8, 16]:
            # train on first 80%
            X_tr = X_bytes[:val_start].astype(np.float32)
            y_tr = y[:val_start]
            X_val = X_bytes[val_start:].astype(np.float32)
            y_val = y[val_start:]
            mean_tr = X_tr.mean(axis=0)
            std_tr = X_tr.std(axis=0)
            std_tr[std_tr == 0] = 1.0
            X_tr_n = normalize(X_tr, mean_tr, std_tr)
            X_val_n = normalize(X_val, mean_tr, std_tr)

            # init weights
            W_conv = (rng.uniform(-1, 1, (KERNEL, F)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
            b_conv = np.zeros(F, np.float32)
            W_dense = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
            b_dense = np.zeros(C, np.float32)
            params = [W_conv, b_conv, W_dense, b_dense]
            state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

            n_tr = X_tr_n.shape[0]
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
            t = 0
            for _ in range(epochs):
                order = rng.permutation(n_tr)
                for s in range(0, n_tr, BATCH):
                    idx_b = order[s:s + BATCH]
                    x_b = X_tr_n[idx_b]
                    y_b = y_tr[idx_b]
                    # forward
                    h = conv1d_forward(x_b, W_conv, b_conv)  # (b, d, F)
                    p = pool_forward(h)                       # (b, F)
                    logits = dense_forward(p, W_dense, b_dense)  # (b, C)
                    # backward
                    g_logits = softmax_cross_entropy_grad(logits, y_b)  # (b, C)
                    g_dense_W = p.T @ g_logits + L2 * W_dense
                    g_dense_b = g_logits.sum(axis=0)
                    g_p = g_logits @ W_dense.T  # (b, F)
                    # pool gradient: max positions
                    g_h = np.zeros_like(h)
                    max_idx = h.argmax(axis=1)  # (b, F)
                    for i in range(len(idx_b)):
                        for f in range(F):
                            g_h[i, max_idx[i, f], f] = g_p[i, f]
                    # conv gradient
                    x_b_pad = np.pad(x_b, ((0, 0), (KERNEL // 2, KERNEL // 2)), mode='constant')
                    g_conv_W = np.zeros_like(W_conv)
                    g_conv_b = np.zeros_like(b_conv)
                    for k in range(KERNEL):
                        for f in range(F):
                            g_conv_W[k, f] = (x_b_pad[:, k:k + d] * g_h[:, :, f]).sum() + L2 * W_conv[k, f]
                    g_conv_b = g_h.sum(axis=(0, 1))
                    g_x = np.zeros_like(x_b)
                    for k in range(KERNEL):
                        for f in range(F):
                            g_x += g_h[:, :, f] * W_conv[k, f]
                    grads = [g_conv_W, g_conv_b, g_dense_W, g_dense_b]
                    t += 1
                    for i, (p, gr) in enumerate(zip(params, grads)):
                        m, v = state[i]
                        m *= 0.9; m += 0.1 * gr
                        v *= 0.999; v += 0.001 * gr * gr
                        m_hat = m / (1 - 0.9 ** t)
                        v_hat = v / (1 - 0.999 ** t)
                        p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # validate
            h_val = conv1d_forward(X_val_n, W_conv, b_conv)
            p_val = pool_forward(h_val)
            logits_val = dense_forward(p_val, W_dense, b_dense)
            preds = logits_val.argmax(axis=1)
            acc = (preds == y_val).mean()
            if acc > best_acc:
                best_acc = acc
                best_params = (W_conv.copy(), b_conv.copy(), W_dense.copy(), b_dense.copy())

    # retrain on full data with best hyperparameters (fixed F from best_params)
    W_conv, b_conv, W_dense, b_dense = best_params
    X_full = X_bytes.astype(np.float32)
    X_full_n = normalize(X_full, mean_full, std_full)
    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_b = order[s:s + BATCH]
            x_b = X_full_n[idx_b]
            y_b = y[idx_b]
            h = conv1d_forward(x_b, W_conv, b_conv)
            p = pool_forward(h)
            logits = dense_forward(p, W_dense, b_dense)
            g_logits = softmax_cross_entropy_grad(logits, y_b)
            g_dense_W = p.T @ g_logits + L2 * W_dense
            g_dense_b = g_logits.sum(axis=0)
            g_p = g_logits @ W_dense.T
            g_h = np.zeros_like(h)
            max_idx = h.argmax(axis=1)
            for i in range(len(idx_b)):
                for f in range(FILTERS):
                    g_h[i, max_idx[i, f], f] = g_p[i, f]
            x_b_pad = np.pad(x_b, ((0, 0), (KERNEL // 2, KERNEL // 2)), mode='constant')
            g_conv_W = np.zeros_like(W_conv)
            g_conv_b = np.zeros_like(b_conv)
            for k in range(KERNEL):
                for f in range(FILTERS):
                    g_conv_W[k, f] = (x_b_pad[:, k:k + d] * g_h[:, :, f]).sum() + L2 * W_conv[k, f]
            g_conv_b = g_h.sum(axis=(0, 1))
            grads = [g_conv_W, g_conv_b, g_dense_W, g_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, KERNEL, FILTERS, C)
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index per record.
 * Weights format: magic 0x434E4E31, d, K, F, C; float32 mean[d], std[d], conv_w[K*F], conv_b[F], dense_w[F*C], dense_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (C < 1 || C > 256 || K != 3 || F != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)K * F + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)K * F;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inorm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            inorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding same (K=3, pad=1)
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // pad=1
                    if (idx >= 0 && idx < d) {
                        sum += inorm[idx] * conv_w[kk * F + f];
                    }
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * dense_w[f * C + c];
            }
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