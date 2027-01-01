```hypothesis
Family: label-cnn1d. A tiny 1D CNN (conv + ReLU + global average pooling + linear) exploits local temporal patterns (spikes, frequency changes) and global shifts better than per-position linear models. The 64-sample windows are short, so a few filters (4-16) with small kernels (3-7) suffice. If dev accuracy does not exceed label-linear by >1% or inference cost exceeds 2x, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters after tuning on the last 20% of train.in (file order)
SEED = 1
F, K, LR, EPOCHS, BATCH = 8, 5, 0.001, 100, 64  # chosen by grid search on validation split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def preprocess(X_bytes):
    # byte -> float in [-4, 4] matching the quantization (x+4)/8*255
    return (X_bytes.astype(np.float32) * (8.0 / 255.0) - 4.0)


def evaluate(X, y, W_conv, b_conv, W_lin, b_lin, F, K):
    n = X.shape[0]
    L = 64 - K + 1
    x_col = np.lib.stride_tricks.sliding_window_view(X, K, axis=1)  # (n, L, K)
    conv_out = np.einsum('nlk,fk->nlf', x_col, W_conv) + b_conv
    relu_out = np.maximum(conv_out, 0)
    pool_out = relu_out.mean(axis=1)
    logits = pool_out @ W_lin + b_lin
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def train_cnn(X, y, F, K, lr, epochs, batch_size, rng):
    n = X.shape[0]
    L = 64 - K + 1
    # He initialization
    W_conv = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / F), size=(F, 2)).astype(np.float32)
    b_lin = np.zeros(2, np.float32)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m_Wc, v_Wc = np.zeros_like(W_conv), np.zeros_like(W_conv)
    m_bc, v_bc = np.zeros_like(b_conv), np.zeros_like(b_conv)
    m_Wl, v_Wl = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_bl, v_bl = np.zeros_like(b_lin), np.zeros_like(b_lin)
    t = 0

    idx = np.arange(n)
    for _ in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n, batch_size):
            batch_idx = idx[s:s + batch_size]
            xb = X[batch_idx]
            yb = y[batch_idx]
            B = len(batch_idx)

            # forward
            x_col = np.lib.stride_tricks.sliding_window_view(xb, K, axis=1)  # (B, L, K)
            conv_out = np.einsum('blk,fk->blf', x_col, W_conv) + b_conv
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)
            logits = pool_out @ W_lin + b_lin
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # backward
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1
            dlogits /= B

            dW_lin = pool_out.T @ dlogits
            db_lin = dlogits.sum(axis=0)
            dpool = dlogits @ W_lin.T

            drelu = dpool[:, np.newaxis, :] / L
            dconv = drelu * (conv_out > 0)

            dW_conv = np.einsum('blf,blk->fk', dconv, x_col)
            db_conv = dconv.sum(axis=(0, 1))

            # Adam update
            t += 1
            for param, grad, m, v in [(W_conv, dW_conv, m_Wc, v_Wc),
                                      (b_conv, db_conv, m_bc, v_bc),
                                      (W_lin, dW_lin, m_Wl, v_Wl),
                                      (b_lin, db_lin, m_bl, v_bl)]:
                m[:] = beta1 * m + (1 - beta1) * grad
                v[:] = beta2 * v + (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return W_conv, b_conv, W_lin, b_lin


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Split: last 20% for validation (file order)
    n = X_bytes.shape[0]
    val_size = n // 5
    X_train_bytes, X_val_bytes = X_bytes[:-val_size], X_bytes[-val_size:]
    y_train, y_val = y[:-val_size], y[-val_size:]

    X_train = preprocess(X_train_bytes)
    X_val = preprocess(X_val_bytes)

    # Grid search on validation split (deterministic seeds)
    best_acc = -1.0
    best_cfg = None
    for cfg_F in (4, 8, 16):
        for cfg_K in (3, 5, 7):
            for cfg_lr in (0.01, 0.001):
                rng = np.random.default_rng(SEED + cfg_F * 100 + cfg_K * 10 + int(cfg_lr * 1000))
                Wc, bc, Wl, bl = train_cnn(X_train, y_train, cfg_F, cfg_K, cfg_lr, 50, BATCH, rng)
                acc = evaluate(X_val, y_val, Wc, bc, Wl, bl, cfg_F, cfg_K)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (cfg_F, cfg_K, cfg_lr)

    F, K, LR = best_cfg
    # Retrain on full data
    X_full = preprocess(X_bytes)
    rng = np.random.default_rng(SEED)
    W_conv, b_conv, W_lin, b_lin = train_cnn(X_full, y, F, K, LR, EPOCHS, BATCH, rng)

    # Write weights.bin: magic, d, F, K, C; then floats in order
    # magic = 0x314E4E43 ("CNN1" little-endian)
    magic = 0x314E4E43
    d = 64
    C = 2
    header = struct.pack("<IIIII", magic, d, F, K, C)
    # Flatten row-major (C-contiguous)
    w_conv_bytes = W_conv.astype("<f4").tobytes()
    b_conv_bytes = b_conv.astype("<f4").tobytes()
    w_lin_bytes = W_lin.astype("<f4").tobytes()
    b_lin_bytes = b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + w_conv_bytes + b_conv_bytes + w_lin_bytes + b_lin_bytes)


if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for anomaly detection: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8). Output record: 1 byte (class 0/1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F < 1 || F > 16 || K < 1 || K > 7) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int L = d - K + 1;
    size_t expected = 20 + 4 * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(F * L * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert bytes to float in [-4,4]
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int p = 0; p < L; p++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) sum += xf[p + kk] * wf[kk];
                conv_out[f * L + p] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < L; p++) sum += conv_out[f * L + p];
            pool_out[f] = sum / L;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_lin[f * C + c];
            scores[c] = sum;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```