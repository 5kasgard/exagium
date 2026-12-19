```hypothesis
Family: label-conv1d — a tiny 1D CNN with shared byte embeddings.  
Why: Anomalies (spikes, level shifts, frequency changes) are local or global temporal patterns; a convolutional layer with weight sharing across the 64-sample window captures these translation-invariantly, while the linear baseline only sees per-position statistics.  
Failure signal: If dev accuracy ≤ label-linear (≈0.95) or inference cost exceeds 2× label-linear, the family does not justify its complexity.
```

```python
"""label-conv1d: 1D CNN with byte embeddings for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: embed(256→E) → conv1d(E→F, kernel K, ReLU) → global max pool → linear(F→2).
Hyperparameters (E,F,K,LR,epochs) chosen on last 20% of train.in (tuning split), then retrain on all.
Weight format (little-endian): magic 0x434E5631, d,E,F,K,C; float32 emb[256*E], W[F*E*K], b[F], W2[C*F], b2[C]."""
import json, math, struct, sys

import numpy as np

# hyperparameter grid (small, fast search)
GRID = [
    {"E": 8, "F": 16, "K": 5, "LR": 3e-3, "EPOCHS": 30},
    {"E": 8, "F": 32, "K": 5, "LR": 3e-3, "EPOCHS": 30},
    {"E": 16, "F": 16, "K": 5, "LR": 3e-3, "EPOCHS": 30},
    {"E": 8, "F": 16, "K": 3, "LR": 3e-3, "EPOCHS": 30},
    {"E": 8, "F": 16, "K": 7, "LR": 3e-3, "EPOCHS": 30},
]
SEED = 1
BATCH = 64
L2 = 1e-4
VALID_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def forward(X, params, E, F, K, C):
    """X: (n, d) uint8. Returns logits (n, C)."""
    emb, W, b, W2, b2 = params
    n, d = X.shape
    # embed
    Z = emb[X]  # (n, d, E)
    # conv1d valid
    out_len = d - K + 1
    conv_out = np.zeros((n, out_len, F), np.float32)
    for f in range(F):
        for k in range(K):
            conv_out[:, :, f] += Z[:, k:k + out_len, :] @ W[f, :, k, :]
        conv_out[:, :, f] += b[f]
    # ReLU
    np.maximum(conv_out, 0, out=conv_out)
    # global max pool over time
    pooled = conv_out.max(axis=1)  # (n, F)
    # linear
    logits = pooled @ W2.T + b2
    return logits


def predict(X, params, E, F, K, C):
    logits = forward(X, params, E, F, K, C)
    return logits.argmax(axis=1).astype(np.int64)


def loss_grad(X, y, params, E, F, K, C):
    """Cross-entropy loss and gradients. Returns (loss, grads)."""
    emb, W, b, W2, b2 = params
    n, d = X.shape
    # forward with intermediates
    Z = emb[X]  # (n, d, E)
    out_len = d - K + 1
    conv_pre = np.zeros((n, out_len, F), np.float32)
    for f in range(F):
        for k in range(K):
            conv_pre[:, :, f] += Z[:, k:k + out_len, :] @ W[f, :, k, :]
        conv_pre[:, :, f] += b[f]
    conv = np.maximum(conv_pre, 0)
    pooled = conv.max(axis=1)  # (n, F)
    logits = pooled @ W2.T + b2
    # softmax + cross-entropy
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    # gradients
    grad_logits = probs
    grad_logits[np.arange(n), y] -= 1.0
    grad_logits /= n
    # linear
    grad_W2 = grad_logits.T @ pooled + L2 * W2
    grad_b2 = grad_logits.sum(axis=0)
    grad_pooled = grad_logits @ W2  # (n, F)
    # max pool: gradient only to max positions
    grad_conv = np.zeros_like(conv)
    max_idx = conv.argmax(axis=1)  # (n, F)
    for i in range(n):
        for f in range(F):
            grad_conv[i, max_idx[i, f], f] = grad_pooled[i, f]
    # ReLU
    grad_conv_pre = grad_conv * (conv_pre > 0)
    # conv
    grad_W = np.zeros_like(W)
    grad_b = np.zeros_like(b)
    grad_Z = np.zeros_like(Z)
    for f in range(F):
        for k in range(K):
            grad_W[f, :, k, :] = Z[:, k:k + out_len, :].transpose(0, 2, 1) @ grad_conv_pre[:, :, f:f+1]
            grad_W[f, :, k, :] = grad_W[f, :, k, :].squeeze(-1) + L2 * W[f, :, k, :]
            grad_Z[:, k:k + out_len, :] += grad_conv_pre[:, :, f:f+1] @ W[f, :, k, :].T
        grad_b[f] = grad_conv_pre[:, :, f].sum()
    # embedding
    grad_emb = np.zeros_like(emb)
    np.add.at(grad_emb, X.ravel(), grad_Z.reshape(-1, E))
    return loss, (grad_emb, grad_W, grad_b, grad_W2, grad_b2)


def train_split(X_tr, y_tr, X_val, y_val, hp):
    E, F, K, LR, EPOCHS = hp["E"], hp["F"], hp["K"], hp["LR"], hp["EPOCHS"]
    d = X_tr.shape[1]
    C = 2
    rng = np.random.default_rng(SEED)
    # init
    emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    W = rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K, E)).astype(np.float32)  # wait, shape wrong
    # Correct: W[f, e_in, k, e_out]? Actually conv: input (E) -> output (F). Kernel: (F, E, K).
    W = rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K)).astype(np.float32)
    b = np.zeros(F, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / F), (C, F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W, b, W2, b2]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_tr.shape[0]
    best_val_acc = -1.0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            loss, grads = loss_grad(Xb, yb, params, E, F, K, C)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        y_pred = predict(X_val, params, E, F, K, C)
        val_acc = accuracy(y_val, y_pred)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_val_acc, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    # split: last 20% for tuning
    n = X.shape[0]
    split = int(n * (1 - VALID_FRAC))
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    # grid search
    best_hp = None
    best_val = -1.0
    best_params = None
    for hp in GRID:
        val_acc, params = train_split(X_tr, y_tr, X_val, y_val, hp)
        if val_acc > best_val:
            best_val = val_acc
            best_hp = hp
            best_params = params
    # retrain on all data with best_hp
    E, F, K = best_hp["E"], best_hp["F"], best_hp["K"]
    LR, EPOCHS = best_hp["LR"], best_hp["EPOCHS"]
    rng = np.random.default_rng(SEED)
    emb = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    W = rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K)).astype(np.float32)
    b = np.zeros(F, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / F), (C, F)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W, b, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_grad(Xb, yb, params, E, F, K, C)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # save weights
    emb, W, b, W2, b2 = params
    # flatten in order: emb[256*E], W[F*E*K], b[F], W2[C*F], b2[C]
    out = struct.pack("<5i", 0x434E5631, d, E, F, K, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1).
 * Weight format (little-endian): magic 0x434E5631, d,E,F,K,C; float32 emb[256*E], W[F*E*K], b[F], W2[C*F], b2[C].
 * C11, libc+libm only. Validates weights size; never reads past buffers. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E <= 0 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (256L * E + (long)F * E * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W = emb + 256L * E;
    const float *b = W + (long)F * E * K;
    const float *W2 = b + F;
    const float *b2 = W2 + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_pre = malloc(sizeof(float) * (d - K + 1) * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embed
        // We'll compute conv directly without storing full embedded sequence to save memory.
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < out_len; t++) {
                float sum = b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = W + ((long)f * E * K + kk * E);
                    const float *e = emb + (long)xi[t + kk] * E;
                    for (int c = 0; c < E; c++) sum += e[c] * w[c];
                }
                conv_pre[(long)t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -INFINITY;
            for (int t = 0; t < out_len; t++) {
                float v = conv_pre[(long)t * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W2[(long)c * F + f];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```