```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). The anomalies (spike, level shift, frequency change) manifest as local temporal patterns; a small convolutional layer can detect these motifs better than a per-position linear model. The model uses per-position z-scored inputs, a single 1D convolution (8 filters, kernel 3), ReLU, global max pooling, and a linear classifier. It should beat label-linear on dev accuracy with similar or lower CPU cost. If dev accuracy does not improve, the anomalies may not be locally discriminative or the linear model already captures them.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 12345
BATCH = 64
MAX_EPOCHS = 50
CONFIGS = [
    {"F": 8, "K": 3, "lr": 3e-3},
    {"F": 16, "K": 3, "lr": 3e-3},
    {"F": 8, "K": 5, "lr": 3e-3},
    {"F": 16, "K": 5, "lr": 1e-3},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, means, stds):
    return (X.astype(np.float32) - means) / stds

def forward(X, W_conv, b_conv, W_lin, b_lin, K):
    B, d = X.shape
    F = W_conv.shape[0]
    L = d - K + 1
    conv_out = np.zeros((B, L, F), np.float32)
    for f in range(F):
        w = W_conv[f, 0]
        for l in range(L):
            conv_out[:, l, f] = np.dot(X[:, l:l+K], w) + b_conv[f]
    relu_out = np.maximum(conv_out, 0)
    pool_out = relu_out.max(axis=1)
    logits = pool_out @ W_lin.T + b_lin
    return logits, conv_out, relu_out, pool_out

def backward(X, y, conv_out, relu_out, pool_out, W_lin, K, lr, params, state, t):
    B = X.shape[0]
    F = W_lin.shape[1]
    L = conv_out.shape[1]
    logits = pool_out @ W_lin.T + state[3]  # b_lin
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    grad_logits = probs
    grad_logits[np.arange(B), y] -= 1.0
    grad_logits /= B

    grad_W_lin = grad_logits.T @ pool_out
    grad_b_lin = grad_logits.sum(axis=0)
    grad_pool = grad_logits @ W_lin
    grad_relu = grad_pool[:, None, :] * (conv_out > 0)

    grad_W_conv = np.zeros_like(params[0])
    grad_b_conv = np.zeros_like(params[1])
    for f in range(F):
        for l in range(L):
            g = grad_relu[:, l, f]
            grad_W_conv[f, 0] += (g[:, None] * X[:, l:l+K]).sum(axis=0)
            grad_b_conv[f] += g.sum()

    grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t += 1
    for i, (p, gr) in enumerate(zip(params, grads)):
        m, v = state[i]
        m[:] = beta1 * m + (1 - beta1) * gr
        v[:] = beta2 * v + (1 - beta2) * (gr * gr)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return t

def evaluate(X, y, W_conv, b_conv, W_lin, b_lin, K):
    logits, *_ = forward(X, W_conv, b_conv, W_lin, b_lin, K)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    means = X_train.mean(axis=0).astype(np.float32)
    stds = X_train.std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0
    X_train_n = normalize(X_train, means, stds)
    X_val_n = normalize(X_val, means, stds)

    best_acc = -1
    best_cfg = None
    best_params = None

    for cfg in CONFIGS:
        F, K, lr = cfg["F"], cfg["K"], cfg["lr"]
        rng = np.random.default_rng(SEED)
        W_conv = rng.normal(0, math.sqrt(2.0 / (1 * K)), size=(F, 1, K)).astype(np.float32)
        b_conv = np.zeros(F, np.float32)
        W_lin = rng.normal(0, math.sqrt(2.0 / F), size=(2, F)).astype(np.float32)
        b_lin = np.zeros(2, np.float32)
        params = [W_conv, b_conv, W_lin, b_lin]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0

        for _ in range(MAX_EPOCHS):
            idx = rng.permutation(len(X_train_n))
            for s in range(0, len(idx), BATCH):
                batch_idx = idx[s:s+BATCH]
                x = X_train_n[batch_idx]
                yy = y_train[batch_idx]
                logits, conv_out, relu_out, pool_out = forward(x, W_conv, b_conv, W_lin, b_lin, K)
                t = backward(x, yy, conv_out, relu_out, pool_out, W_lin, K, lr, params, state, t)

        acc = evaluate(X_val_n, y_val, W_conv, b_conv, W_lin, b_lin, K)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = (W_conv.copy(), b_conv.copy(), W_lin.copy(), b_lin.copy())

    # Retrain on full data
    means_full = X.mean(axis=0).astype(np.float32)
    stds_full = X.std(axis=0).astype(np.float32)
    stds_full[stds_full == 0] = 1.0
    X_full_n = normalize(X, means_full, stds_full)

    F, K, lr = best_cfg["F"], best_cfg["K"], best_cfg["lr"]
    rng = np.random.default_rng(SEED)
    W_conv = rng.normal(0, math.sqrt(2.0 / (1 * K)), size=(F, 1, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = rng.normal(0, math.sqrt(2.0 / F), size=(2, F)).astype(np.float32)
    b_lin = np.zeros(2, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(MAX_EPOCHS):
        idx = rng.permutation(len(X_full_n))
        for s in range(0, len(idx), BATCH):
            batch_idx = idx[s:s+BATCH]
            x = X_full_n[batch_idx]
            yy = y[batch_idx]
            logits, conv_out, relu_out, pool_out = forward(x, W_conv, b_conv, W_lin, b_lin, K)
            t = backward(x, yy, conv_out, relu_out, pool_out, W_lin, K, lr, params, state, t)

    # Export weights
    magic = 0x434E4E31  # "CNN1"
    d = X.shape[1]
    C = 2
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<IIIII", magic, d, F, K, C))
        f.write(means_full.astype("<f4").tobytes())
        f.write(stds_full.astype("<f4").tobytes())
        f.write(W_conv.astype("<f4").tobytes())
        f.write(b_conv.astype("<f4").tobytes())
        f.write(W_lin.astype("<f4").tobytes())
        f.write(b_lin.astype("<f4").tobytes())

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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + (long)d * 2 * 4 + (long)F * K * 4 + (long)F * 4 + (long)C * F * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *means = (float *)(hd + 5);
    float *stds = means + d;
    float *W_conv = stds + d;
    float *b_conv = W_conv + (long)F * K;
    float *W_lin = b_conv + F;
    float *b_lin = W_lin + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int L = d - K + 1;

    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * L * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            float val = (float)xi[j];
            norm[j] = (val - means[j]) / stds[j];
        }
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + (long)f * K;
            float b = b_conv[f];
            for (int l = 0; l < L; l++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += norm[l + kk] * w[kk];
                }
                conv_out[(long)l * F + f] = sum > 0 ? sum : 0;
            }
        }
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f];
            for (int l = 1; l < L; l++) {
                float v = conv_out[(long)l * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * W_lin[(long)c * F + f];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```