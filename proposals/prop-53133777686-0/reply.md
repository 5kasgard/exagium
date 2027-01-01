```hypothesis
A 1D CNN with global max-pooling captures local anomaly patterns (spikes, steps, frequency shifts) better than a linear model. With 16 filters of kernel 7, the model has ~1k parameters, trains in seconds, and runs at ~2k instructions/item. It should exceed 0.988 accuracy; if dev accuracy ≤0.980 the family is not competitive.
```
```python
import json, math, struct, sys
from numpy.lib.stride_tricks import sliding_window_view
import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
F = 16          # number of filters
K = 7           # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 80     # max epochs; early stopping on validation
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2

    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split: last 20% for validation (tuning split)
    val_start = int(0.8 * n)
    X_train, y_train = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]

    # Per-byte normalization on training part
    mu = X_train.mean(axis=0).astype(np.float32)
    sd = X_train.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X):
        return ((X.astype(np.float32) - mu) / sd)

    X_train_n = normalize(X_train)
    X_val_n = normalize(X_val)

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, d)
        win = sliding_window_view(Xb, K, axis=1)          # (B, d-K+1, K)
        conv = np.einsum('btk,fk->btf', win, W_conv) + b_conv  # (B, T, F)
        relu = np.maximum(conv, 0)
        pool = relu.max(axis=1)                           # (B, F)
        logits = pool @ W_lin + b_lin                     # (B, C)
        return win, conv, relu, pool, logits

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # (B, C)

    best_val_acc = -1.0
    best_params = None
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(X_train_n))
        for s in range(0, len(X_train_n), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train_n[idx], y_train[idx]
            B = len(xb)

            win, conv, relu, pool, logits = forward(xb)
            g_logits = loss_grad(logits, yb)  # (B, C)

            # Linear grads
            g_W_lin = pool.T @ g_logits + L2 * W_lin
            g_b_lin = g_logits.sum(axis=0)

            # Pool grad: (B, F)
            g_pool = g_logits @ W_lin.T

            # ReLU grad
            g_relu = np.zeros_like(relu)
            g_relu[relu > 0] = g_pool[:, None, :]  # broadcast over T

            # Conv grads
            g_W_conv = np.einsum('btk,btf->fk', win, g_relu) + L2 * W_conv
            g_b_conv = g_relu.sum(axis=(0,1))

            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation accuracy
        _, _, _, pool_val, logits_val = forward(X_val_n)
        preds = logits_val.argmax(axis=1)
        val_acc = (preds == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch

    print(f"Best val acc: {best_val_acc:.4f} at epoch {best_epoch}", file=sys.stderr)

    # Retrain on full data for best_epoch epochs
    X_full_n = normalize(X)
    W_conv, b_conv, W_lin, b_lin = best_params
    m = [np.zeros_like(p) for p in best_params]
    v = [np.zeros_like(p) for p in best_params]
    t = 0

    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_full_n[idx], y[idx]
            win, conv, relu, pool, logits = forward(xb)
            g_logits = loss_grad(logits, yb)

            g_W_lin = pool.T @ g_logits + L2 * W_lin
            g_b_lin = g_logits.sum(axis=0)
            g_pool = g_logits @ W_lin.T
            g_relu = np.zeros_like(relu)
            g_relu[relu > 0] = g_pool[:, None, :]
            g_W_conv = np.einsum('btk,btf->fk', win, g_relu) + L2 * W_conv
            g_b_conv = g_relu.sum(axis=(0,1))

            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip([W_conv, b_conv, W_lin, b_lin], grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x414E4F46  # "ANOF"
    header = struct.pack("<5i", magic, d, F, K, C)
    blob = (header +
            mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(blob)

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 20 +
        (size_t)d * 4 * 2 +         // mu, sd
        (size_t)F * K * 4 +         // W_conv
        (size_t)F * 4 +             // b_conv
        (size_t)F * C * 4 +         // W_lin
        (size_t)C * 4;              // b_lin
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize on the fly
        float xnorm[64];
        for (int j = 0; j < d; j++)
            xnorm[j] = (xi[j] - mu[j]) / sd[j];

        // convolution + ReLU + global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t <= d - K; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++)
                    sum += xnorm[t + kk] * W_conv[(size_t)f * K + kk];
                if (sum > 0 && sum > maxv) maxv = sum;
            }
            pool[f] = (maxv == -1e30f) ? 0.0f : maxv;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++)
                sum += pool[f] * W_lin[(size_t)f * C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```