```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel=3) with global max-pooling on per-position z-scored bytes.
Why: anomalies are local (spikes) or spectral (frequency shifts) – a linear model on independent positions cannot capture these temporal patterns. Convolution + max-pooling is shift-invariant and cheap.
Failure: if dev accuracy does not beat label-linear by ≥1 pp, the extra complexity is not justified.
```

```python
"""label-conv1d: 1D CNN with global max-pooling for anomaly detection.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
KERNEL_SIZE = 3
CANDIDATE_K = [4, 8, 16]          # tuned on last 20% of train.in
LR, L2, BATCH, EPOCHS_TUNE, EPOCHS_FULL = 1e-3, 1e-4, 64, 15, 60
MAGIC = 0x434E5631  # 'CNV1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize_table(X):
    """X: (n, d) uint8 -> mean, std per position, and table[d][256] float32."""
    d = X.shape[1]
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    table = np.empty((d, 256), dtype=np.float32)
    for j in range(d):
        table[j] = (np.arange(256, dtype=np.float32) - mean[j]) / std[j]
    return mean, std, table

def apply_table(X, table):
    """X: (n, d) uint8 -> (n, d) float32 using precomputed table."""
    n, d = X.shape
    out = np.empty((n, d), dtype=np.float32)
    for j in range(d):
        out[:, j] = table[j, X[:, j]]
    return out

def init_params(K, d, C, rng):
    # He init for ReLU conv, Xavier for final linear
    scale_conv = math.sqrt(2.0 / KERNEL_SIZE)
    W_conv = rng.normal(0, scale_conv, (K, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    scale_fc = math.sqrt(2.0 / K)
    W_fc = rng.normal(0, scale_fc, (K, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    return W_conv, b_conv, W_fc, b_fc

def forward(X, W_conv, b_conv, W_fc, b_fc):
    """X: (B, d) float32 normalized. Returns logits (B, C), pooled (B, K) for backward."""
    B, d = X.shape
    K = W_conv.shape[0]
    T = d - KERNEL_SIZE + 1
    # convolution + ReLU
    conv_out = np.zeros((B, K, T), dtype=np.float32)
    for k in range(K):
        for t in range(T):
            conv_out[:, k, t] = b_conv[k] + np.dot(X[:, t:t+KERNEL_SIZE], W_conv[k])
    np.maximum(conv_out, 0, out=conv_out)  # ReLU
    # global max pooling
    pooled = conv_out.max(axis=2)  # (B, K)
    # final linear
    logits = pooled @ W_fc + b_fc
    return logits, pooled, conv_out

def loss_grad(logits, y):
    """Softmax cross-entropy gradient w.r.t logits."""
    B = logits.shape[0]
    max_logit = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - max_logit)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # (B, C)

def backward(X, pooled, conv_out, W_fc, grad_logits, y):
    """Compute gradients for all params. Returns dW_conv, db_conv, dW_fc, db_fc."""
    B, d = X.shape
    K, C = W_fc.shape
    T = conv_out.shape[2]
    # gradients for final linear
    dW_fc = pooled.T @ grad_logits  # (K, C)
    db_fc = grad_logits.sum(axis=0)  # (C,)
    # gradient w.r.t pooled
    grad_pooled = grad_logits @ W_fc.T  # (B, K)
    # gradient w.r.t conv_out (only where ReLU was active)
    grad_conv = np.zeros_like(conv_out)
    for k in range(K):
        max_idx = conv_out[:, k, :].argmax(axis=1)  # (B,)
        for b in range(B):
            grad_conv[b, k, max_idx[b]] = grad_pooled[b, k]
    # gradients for conv weights and biases
    dW_conv = np.zeros_like(W_conv)
    db_conv = np.zeros(K, dtype=np.float32)
    for k in range(K):
        db_conv[k] = grad_conv[:, k, :].sum()
        for t in range(T):
            dW_conv[k] += (X[:, t] * grad_conv[:, k, t]).sum()
    return dW_conv, db_conv, dW_fc, db_fc

def train_loop(X, y, X_val, y_val, K, d, C, rng, epochs):
    W_conv, b_conv, W_fc, b_fc = init_params(K, d, C, rng)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, conv_out = forward(xb, W_conv, b_conv, W_fc, b_fc)
            grad_logits = loss_grad(logits, yb)
            dW_conv, db_conv, dW_fc, db_fc = backward(xb, pooled, conv_out, W_fc, grad_logits, yb)
            grads = [dW_conv, db_conv, dW_fc, db_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)
    # validation accuracy
    logits_val, _, _ = forward(X_val, W_conv, b_conv, W_fc, b_fc)
    acc = (logits_val.argmax(axis=1) == y_val).mean()
    return params, acc

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_val = n // 5
    idx_train = np.arange(n - n_val)
    idx_val = np.arange(n - n_val, n)

    # compute normalization on training portion only (for tuning)
    _, _, table_train = normalize_table(X[idx_train])
    X_train_norm = apply_table(X[idx_train], table_train)
    X_val_norm = apply_table(X[idx_val], table_train)

    rng = np.random.default_rng(SEED)
    best_K, best_acc, best_params = None, -1, None
    for K in CANDIDATE_K:
        rng_k = np.random.default_rng(SEED + K)  # deterministic per K
        params, acc = train_loop(X_train_norm, y[idx_train], X_val_norm, y[idx_val],
                                 K, d, C, rng_k, EPOCHS_TUNE)
        if acc > best_acc:
            best_acc, best_K, best_params = acc, K, params
    print(f"Tuned K={best_K}, val_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on all data with best_K
    _, _, table_full = normalize_table(X)
    X_full_norm = apply_table(X, table_full)
    rng_full = np.random.default_rng(SEED + best_K + 1000)
    final_params, _ = train_loop(X_full_norm, y, X_full_norm, y,  # dummy val
                                 best_K, d, C, rng_full, EPOCHS_FULL)
    W_conv, b_conv, W_fc, b_fc = final_params

    # pack weights: magic, d, K, kernel_size, C
    header = struct.pack("<5i", MAGIC, d, best_K, KERNEL_SIZE, C)
    # table: d*256 floats
    table_bytes = table_full.astype("<f4").tobytes()
    # conv weights: K * kernel_size
    conv_w_bytes = W_conv.astype("<f4").tobytes()
    # conv biases: K
    conv_b_bytes = b_conv.astype("<f4").tobytes()
    # fc weights: K * C
    fc_w_bytes = W_fc.astype("<f4").tobytes()
    # fc biases: C
    fc_b_bytes = b_fc.astype("<f4").tobytes()

    out = header + table_bytes + conv_w_bytes + conv_b_bytes + fc_w_bytes + fc_b_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D CNN with global max-pooling. Input: d bytes (64). Output: 1 byte class. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], kernel = hd[3], C = hd[4];
    if (C < 1 || C > 256 || kernel != 3) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 + (long)K * kernel + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *table = (const float *)(hd + 5);
    const float *W_conv = table + (long)d * 256;
    const float *b_conv = W_conv + (long)K * kernel;
    const float *W_fc = b_conv + K;
    const float *b_fc = W_fc + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm_in = malloc(d * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize via lookup table */
        for (int j = 0; j < d; j++)
            norm_in[j] = table[(long)j * 256 + xi[j]];

        /* convolution + ReLU + global max pooling */
        int T = d - kernel + 1;
        for (int f = 0; f < K; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < T; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < kernel; kk++)
                    sum += norm_in[t + kk] * W_conv[(long)f * kernel + kk];
                if (sum > 0.0f && sum > maxv) maxv = sum;
            }
            pooled[f] = maxv;
        }

        /* final linear layer */
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < K; f++)
                sum += pooled[f] * W_fc[(long)f * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```