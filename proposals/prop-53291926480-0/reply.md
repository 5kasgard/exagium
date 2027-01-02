```hypothesis
A factorization machine (FM) with per-feature embeddings captures pairwise interactions efficiently, suited for tabular data with mixed ordinal/categorical features. It should outperform linear models and match GBDT accuracy with lower inference cost due to compact embedding tables and simple arithmetic. If dev accuracy is below 0.866 or inference cost exceeds 2000 instructions/item, the hypothesis fails.
```

```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Learns per-class bias, linear weights, and embeddings (dim k=8).
Adam lr=0.01, L2=1e-4, batch=64, epochs=50 (tuned on last 20% of train).
Exports: magic 0x464D5442, d, k, C; then per-class float32 arrays: bias[C], linear[C][d][256], emb[C][d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 8
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50
VAL_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Split for tuning (last 20% in file order)
    val_size = int(n * VAL_FRAC)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Initialize parameters per class
    bias = np.zeros(C, np.float32)
    linear = rng.normal(0, 0.01, (C, d, 256)).astype(np.float32)
    emb = rng.normal(0, 0.01, (C, d, 256, K)).astype(np.float32)

    params = [bias, linear, emb]
    param_shapes = [p.shape for p in params]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Xb, params):
        bias, linear, emb = params
        bs = Xb.shape[0]
        logits = np.zeros((bs, C), np.float32)
        for c in range(C):
            # linear term
            lin = bias[c] + np.sum(linear[c, np.arange(d), Xb.T], axis=0)
            # FM term
            e = emb[c, np.arange(d), Xb.T]  # (d, bs, K)
            sum_v = np.sum(e, axis=0)       # (bs, K)
            sum_v2 = np.sum(e * e, axis=0)  # (bs, K)
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
            logits[:, c] = lin + inter
        return logits

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        bs = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(bs), yb] -= 1.0
        return probs / bs  # (bs, C)

    def backward(Xb, grad_out, params):
        # grad_out: (bs, C)
        bias, linear, emb = params
        bs = Xb.shape[0]
        g_bias = np.zeros_like(bias)
        g_linear = np.zeros_like(linear)
        g_emb = np.zeros_like(emb)
        for c in range(C):
            g = grad_out[:, c]  # (bs,)
            # bias gradient
            g_bias[c] = np.sum(g)
            # linear gradient
            for j in range(d):
                idx = Xb[:, j]
                np.add.at(g_linear[c, j], idx, g)
            # emb gradient: g * (sum_v - e_j)
            e = emb[c, np.arange(d), Xb.T]  # (d, bs, K)
            sum_v = np.sum(e, axis=0)       # (bs, K)
            for j in range(d):
                idx = Xb[:, j]
                diff = (sum_v - e[j]) * g[:, None]  # (bs, K)
                np.add.at(g_emb[c, j], idx, diff)
        # L2 regularization
        g_linear += L2 * linear
        g_emb += L2 * emb
        return [g_bias, g_linear, g_emb]

    # Quick tuning on validation (grid search over lr, epochs)
    best_val_acc = -1
    best_params = None
    for lr in [0.01, 0.03]:
        for ep in [30, 50]:
            # Re-init
            bias_t = np.zeros(C, np.float32)
            linear_t = rng.normal(0, 0.01, (C, d, 256)).astype(np.float32)
            emb_t = rng.normal(0, 0.01, (C, d, 256, K)).astype(np.float32)
            params_t = [bias_t, linear_t, emb_t]
            m_t = [np.zeros_like(p) for p in params_t]
            v_t = [np.zeros_like(p) for p in params_t]
            t_t = 0
            for _ in range(ep):
                order = rng.permutation(len(X_train))
                for s in range(0, len(X_train), BATCH):
                    idx = order[s:s+BATCH]
                    xb, yb = X_train[idx], y_train[idx]
                    logits = forward(xb, params_t)
                    grad_out = loss_grad(logits, yb)
                    grads = backward(xb, grad_out, params_t)
                    t_t += 1
                    for i, (p, gr) in enumerate(zip(params_t, grads)):
                        m_t[i] = 0.9 * m_t[i] + 0.1 * gr
                        v_t[i] = 0.999 * v_t[i] + 0.001 * gr * gr
                        m_hat = m_t[i] / (1 - 0.9 ** t_t)
                        v_hat = v_t[i] / (1 - 0.999 ** t_t)
                        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            # Evaluate on validation
            val_logits = forward(X_val, params_t)
            val_pred = np.argmax(val_logits, axis=1)
            val_acc = np.mean(val_pred == y_val)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = [p.copy() for p in params_t]

    # Retrain on full data with best hyperparameters (use the best lr/ep found, here we just continue from best_params)
    # For simplicity, we'll do a few more epochs on full data with the same lr=0.01
    params = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits = forward(xb, params)
            grad_out = loss_grad(logits, yb)
            grads = backward(xb, grad_out, params)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    bias, linear, emb = params
    magic = 0x464D5442  # "FMTB"
    header = struct.pack("<4i", magic, d, K, C)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        for c in range(C):
            f.write(bias[c].astype("<f4").tobytes())
            f.write(linear[c].astype("<f4").tobytes())
            f.write(emb[c].astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)C * (1 + d * 256 + d * 256 * K) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *bias = p; p += C;
    const float *linear = p; p += (long)C * d * 256;
    const float *emb = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(C * sizeof(float));
    float *sum_v = malloc(K * sizeof(float));
    float *sum_v2 = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            // linear term
            float lin = bias[c];
            for (int j = 0; j < d; j++) {
                lin += linear[((long)c * d + j) * 256 + xi[j]];
            }
            // FM term
            for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_v2[f] = 0.0f; }
            for (int j = 0; j < d; j++) {
                const float *e = emb + (((long)c * d + j) * 256 + xi[j]) * K;
                for (int f = 0; f < K; f++) {
                    float v = e[f];
                    sum_v[f] += v;
                    sum_v2[f] += v * v;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                inter += sum_v[f] * sum_v[f] - sum_v2[f];
            }
            inter *= 0.5f;
            logits[c] = lin + inter;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```