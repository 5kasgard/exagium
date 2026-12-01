```hypothesis
Family: label-fm (Factorization Machine). Adult has 14 mixed ordinal/categorical features binned to 256 values each. A pairwise FM captures feature interactions with low-rank embeddings (k=8) and adds minimal cost over linear. It should beat label-linear (0.8524) on dev while staying fast. If dev accuracy ≤0.853 or inference cost >2× label-linear, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes each of d bytes as a categorical with 256 values. Model: bias[C] + linear[d*256][C] + (sum_emb @ V) where sum_emb = sum over features of E[d*256][k].
Tunes k and lr on last 20% of train.in, then trains on all data. Exports binary weights."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters for final training (will be tuned on tuning split)
SEED = 1
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Grid for tuning
K_GRID = [4, 8, 16]
LR_GRID = [1e-3, 3e-3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) -> grad_logits (B, C)"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return (probs / B).astype(np.float32)


def evaluate_accuracy(X_idx, y, W_lin, E, V, b, C):
    """X_idx: (n, d) int32 indices into flat arrays."""
    n = X_idx.shape[0]
    correct = 0
    for i in range(n):
        idx = X_idx[i]
        acc = b.copy()
        sum_emb = np.zeros(V.shape[0], dtype=np.float32)
        for j in idx:
            acc += W_lin[j]
            sum_emb += E[j]
        acc += sum_emb @ V
        pred = np.argmax(acc)
        if pred == y[i]:
            correct += 1
    return correct / n


def train_model(X_idx, y, config, epochs, rng):
    """Train FM on given data, return parameters."""
    k = config['k']
    lr = config['lr']
    n, d = X_idx.shape
    C = 2
    flat_size = d * 256

    # Initialize parameters
    W_lin = (rng.uniform(-1, 1, (flat_size, C)) * math.sqrt(6.0 / flat_size)).astype(np.float32)
    E = (rng.uniform(-1, 1, (flat_size, k)) * math.sqrt(6.0 / k)).astype(np.float32)
    V = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    params = [W_lin, E, V, b]
    # Adam state: m, v for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_idx = X_idx[idx]  # (B, d)
            yy = y[idx]
            B = len(yy)

            # Forward
            # Flatten indices for gathering
            flat_idx = batch_idx.ravel()  # (B*d,)
            W_batch = W_lin[flat_idx].reshape(B, d, C)  # (B, d, C)
            E_batch = E[flat_idx].reshape(B, d, k)      # (B, d, k)

            linear_part = W_batch.sum(axis=1)           # (B, C)
            sum_emb = E_batch.sum(axis=1)               # (B, k)
            interaction = sum_emb @ V                   # (B, C)
            logits = linear_part + interaction + b      # (B, C)

            # Backward
            grad_logits = softmax_cross_entropy_grad(logits, yy)  # (B, C)

            grad_b = grad_logits.sum(axis=0)                     # (C,)
            grad_V = sum_emb.T @ grad_logits                      # (k, C)
            grad_sum_emb = grad_logits @ V.T                      # (B, k)

            # Gradients for W_lin and E: each feature gets the same grad per sample
            grad_W_flat = np.zeros_like(W_lin)
            grad_E_flat = np.zeros_like(E)
            # Repeat grad_logits and grad_sum_emb for each of d features
            np.add.at(grad_W_flat, flat_idx, np.repeat(grad_logits, d, axis=0))
            np.add.at(grad_E_flat, flat_idx, np.repeat(grad_sum_emb, d, axis=0))

            # L2 regularization
            grad_W_flat += L2 * W_lin
            grad_E_flat += L2 * E
            grad_V += L2 * V
            # no L2 on bias

            grads = [grad_W_flat, grad_E_flat, grad_V, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    return W_lin, E, V, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Build flat indices: each feature j has 256 values -> index = j*256 + value
    X_idx = np.empty_like(X, dtype=np.int32)
    for j in range(d):
        X_idx[:, j] = j * 256 + X[:, j]

    # Split tuning (last 20%)
    tune_size = n // 5
    train_size = n - tune_size
    X_train_idx, X_tune_idx = X_idx[:train_size], X_idx[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)
    # Compute epochs based on full dataset size
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    best_acc = -1.0
    best_config = None
    best_params = None

    for k in K_GRID:
        for lr in LR_GRID:
            config = {'k': k, 'lr': lr}
            # Use a fresh RNG for each config to keep deterministic order
            config_rng = np.random.default_rng(SEED + k * 100 + int(lr * 10000))
            W_lin, E, V, b = train_model(X_train_idx, y_train, config, epochs, config_rng)
            acc = evaluate_accuracy(X_tune_idx, y_tune, W_lin, E, V, b, C)
            if acc > best_acc:
                best_acc = acc
                best_config = config
                best_params = (W_lin.copy(), E.copy(), V.copy(), b.copy())

    # Retrain on full data with best config
    config_rng = np.random.default_rng(SEED + best_config['k'] * 100 + int(best_config['lr'] * 10000))
    W_lin, E, V, b = train_model(X_idx, y, best_config, epochs, config_rng)

    # Write weights.bin
    # Magic: 0x464D4C31 ('FML1'), d, k, C
    flat_size = d * 256
    k = best_config['k']
    out = struct.pack("<4i", 0x464D4C31, d, k, C)
    out += b.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()   # (flat_size, C)
    out += E.astype("<f4").tobytes()       # (flat_size, k)
    out += V.astype("<f4").tobytes()       # (k, C)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax of logits).
 * Weights format: magic(0x464D4C31), d, k, C; float32 b[C], W_lin[d*256*C], E[d*256*k], V[k*C]. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || k < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long flat_size = (long)d * 256;
    long expected = 16
        + 4L * C                       /* b */
        + 4L * flat_size * C           /* W_lin */
        + 4L * flat_size * k           /* E */
        + 4L * k * C;                  /* V */
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *b = p; p += C;
    const float *W_lin = p; p += flat_size * C;
    const float *E = p; p += flat_size * k;
    const float *V = p; p += k * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    float *sum_emb = malloc(sizeof(float) * k);
    if (!acc || !sum_emb) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int u = 0; u < k; u++) sum_emb[u] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            long base = ((long)j * 256 + v);
            const float *w = W_lin + base * C;
            for (int c = 0; c < C; c++) acc[c] += w[c];
            const float *e = E + base * k;
            for (int u = 0; u < k; u++) sum_emb[u] += e[u];
        }

        for (int c = 0; c < C; c++) {
            float val = 0.0f;
            for (int u = 0; u < k; u++) val += sum_emb[u] * V[(long)u * C + c];
            acc[c] += val;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```