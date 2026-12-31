```hypothesis
Family: label-smallcnn. A tiny 1D CNN (K=8 filters, L=5 kernel, ReLU, global max-pool, linear) exploits local temporal patterns (spikes, shifts, frequency changes) better than a linear model. With ~66 parameters it should exceed label-linear's 0.9695 accuracy at similar or lower inference cost (≈2500 multiply-adds/item). Failure: dev accuracy ≤ 0.9695 or instructions/item > 10000.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
K_CHOICES = [4, 8, 16]
L_CHOICES = [3, 5, 7]
LR_CHOICES = [1e-3, 3e-3]
SEED = 1
EPOCHS = 50
BATCH = 64
L2 = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize_bytes(X):
    # X: (n, 64) uint8 -> (n, 64) float32 in [-1, 1]
    return ((X.astype(np.float32) - 127.5) / 127.5)

def conv1d_forward(x, W, b):
    # x: (n, 64), W: (K, L), b: (K,) -> (n, K, 64-L+1)
    n, d = x.shape
    K, L = W.shape
    out_len = d - L + 1
    out = np.zeros((n, K, out_len), np.float32)
    for k in range(K):
        for i in range(out_len):
            out[:, k, i] = x[:, i:i+L] @ W[k] + b[k]
    return out

def max_pool_forward(x):
    # x: (n, K, T) -> (n, K)
    return x.max(axis=2)

def linear_forward(x, W, b):
    # x: (n, K), W: (K, C), b: (C,) -> (n, C)
    return x @ W + b

def softmax_cross_entropy_grad(logits, y):
    # logits: (n, C), y: (n,) -> grad: (n, C)
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_model(X_tr, y_tr, X_val, y_val, K, L, lr):
    rng = np.random.default_rng(SEED)
    # He init for conv
    W_conv = (rng.normal(0, math.sqrt(2.0 / L), (K, L))).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # Xavier for linear
    W_lin = (rng.normal(0, math.sqrt(2.0 / K), (K, 2))).astype(np.float32)
    b_lin = np.zeros(2, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_tr.shape[0]
    best_val = -1
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_tr[idx]
            y = y_tr[idx]
            # forward
            c = conv1d_forward(x, W_conv, b_conv)
            c_relu = np.maximum(c, 0)
            pooled = max_pool_forward(c_relu)
            logits = linear_forward(pooled, W_lin, b_lin)
            # backward
            g = softmax_cross_entropy_grad(logits, y)  # (B, 2)
            # linear grad
            g_lin_W = pooled.T @ g + L2 * W_lin
            g_lin_b = g.sum(axis=0)
            g_pooled = g @ W_lin.T
            # max-pool grad (routing through max indices)
            # We need the indices of max in c_relu for each (n, K)
            max_idx = c_relu.argmax(axis=2)  # (B, K)
            g_relu = np.zeros_like(c_relu)
            for b in range(g_pooled.shape[0]):
                for k in range(K):
                    g_relu[b, k, max_idx[b, k]] = g_pooled[b, k]
            # ReLU grad
            g_conv = g_relu * (c > 0)
            # conv grad
            g_conv_W = np.zeros_like(W_conv)
            g_conv_b = np.zeros_like(b_conv)
            B, K_, T = g_conv.shape
            for k in range(K):
                for i in range(T):
                    g_conv_W[k] += (x[:, i:i+L].T @ g_conv[:, k, i]).sum(axis=0)
                    g_conv_b[k] += g_conv[:, k, i].sum()
            g_conv_W += L2 * W_conv
            # Adam update
            grads = [g_conv_W, g_conv_b, g_lin_W, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        c = conv1d_forward(X_val, W_conv, b_conv)
        c_relu = np.maximum(c, 0)
        pooled = max_pool_forward(c_relu)
        logits = linear_forward(pooled, W_lin, b_lin)
        val_acc = accuracy(logits, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    split = int(0.8 * n_all)  # last 20% for tuning
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]
    X_tr = normalize_bytes(X_tr)
    X_val = normalize_bytes(X_val)

    best_overall = -1
    best_hp = None
    best_weights = None
    for K in K_CHOICES:
        for L in L_CHOICES:
            for lr in LR_CHOICES:
                params, val_acc = train_model(X_tr, y_tr, X_val, y_val, K, L, lr)
                if val_acc > best_overall:
                    best_overall = val_acc
                    best_hp = (K, L, lr)
                    best_weights = params
    print(f"Best hyperparams: K={best_hp[0]}, L={best_hp[1]}, lr={best_hp[2]}, val_acc={best_overall:.4f}", file=sys.stderr)
    # Retrain on all data with best hyperparams
    X_all_norm = normalize_bytes(X_all)
    # Use a few epochs on full data
    rng = np.random.default_rng(SEED)
    K, L, lr = best_hp
    W_conv = best_weights[0]; b_conv = best_weights[1]
    W_lin = best_weights[2]; b_lin = best_weights[3]
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = n_all
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_all_norm[idx]
            y = y_all[idx]
            c = conv1d_forward(x, W_conv, b_conv)
            c_relu = np.maximum(c, 0)
            pooled = max_pool_forward(c_relu)
            logits = linear_forward(pooled, W_lin, b_lin)
            g = softmax_cross_entropy_grad(logits, y)
            g_lin_W = pooled.T @ g + L2 * W_lin
            g_lin_b = g.sum(axis=0)
            g_pooled = g @ W_lin.T
            max_idx = c_relu.argmax(axis=2)
            g_relu = np.zeros_like(c_relu)
            for b in range(g_pooled.shape[0]):
                for k in range(K):
                    g_relu[b, k, max_idx[b, k]] = g_pooled[b, k]
            g_conv = g_relu * (c > 0)
            g_conv_W = np.zeros_like(W_conv)
            g_conv_b = np.zeros_like(b_conv)
            B, K_, T = g_conv.shape
            for k in range(K):
                for i in range(T):
                    g_conv_W[k] += (x[:, i:i+L].T @ g_conv[:, k, i]).sum(axis=0)
                    g_conv_b[k] += g_conv[:, k, i].sum()
            g_conv_W += L2 * W_conv
            grads = [g_conv_W, g_conv_b, g_lin_W, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Pack weights: magic, d, K, L, C, then W_conv (K*L), b_conv (K), W_lin (K*C), b_lin (C)
    d = card["input"]["bytes"]
    C = card["classes"]
    K, L = best_hp[0], best_hp[1]
    magic = 0x534D434E  # "SMCN"
    out = struct.pack("<5i", magic, d, K, L, C)
    out += params[0].astype("<f4").tobytes()  # W_conv (K, L)
    out += params[1].astype("<f4").tobytes()  # b_conv (K)
    out += params[2].astype("<f4").tobytes()  # W_lin (K, C)
    out += params[3].astype("<f4").tobytes()  # b_lin (C)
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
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
    if (nw < 20 || hd[0] != 0x534D434E) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K <= 0 || L <= 0 || L > d) { fprintf(stderr, "bad weights params\n"); return 3; }
    int T = d - L + 1;
    long expected = 20L + 4L * ((long)K * L + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)K * L;
    const float *W_lin = b_conv + K;
    const float *b_lin = W_lin + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * K * T);
    float *pooled = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize to [-1,1]
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;
        // conv + ReLU + max-pool per filter
        for (int f = 0; f < K; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < T; t++) {
                float sum = b_conv[f];
                for (int l = 0; l < L; l++) sum += xf[t + l] * W_conv[(long)f * L + l];
                float v = sum > 0.0f ? sum : 0.0f;
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < K; f++) sum += pooled[f] * W_lin[(long)f * C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```