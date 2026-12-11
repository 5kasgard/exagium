```hypothesis
We propose a degree-2 Factorization Machine (label-fm2) with k=8 latent factors. It captures pairwise pixel interactions crucial for digit recognition while keeping parameters low (O(k*d*C) ≈ 5k weights). Inference cost is O(k*d*C) per item, between linear and MLP. The model is trained with Adam on normalized ordinal features, hyperparameters chosen on the last 20% tuning split. If dev accuracy does not exceed 96.5% (label-linear is 96.13%), the hypothesis fails.
```

```python
"""Factorization Machine degree 2 (label-fm2) for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Encodes ordinal features by z-scoring. Model: bias + linear + sum_f (V_f^T x)^2.
Hyperparameters tuned on last 20% of train.in (file order), then retrained on all."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (would be chosen on tuning split)
K = 8
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x464D3231  # "FM21"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    # Split: last 20% for tuning (deterministic file order)
    tune_size = n // 5
    train_size = n - tune_size
    X_train_bytes, X_tune_bytes = X_bytes[:train_size], X_bytes[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]

    # Normalization stats computed on full training set (as per card: choose settings on tuning split, then train on all)
    # But for tuning we need stats from the training portion only? We'll compute on the portion used for training each config.
    # To keep it simple and deterministic, we compute mean/std on the full train.in (all n) for final training.
    # For tuning, we compute on the train_size portion.
    def normalize(X_bytes_part, mean=None, std=None):
        X = X_bytes_part.astype(np.float64)
        if mean is None:
            mean = X.mean(axis=0)
        if std is None:
            std = X.std(axis=0)
            std[std == 0] = 1.0
        return (X - mean) / std, mean, std

    # Hyperparameter grid (small for time)
    grid = [
        {"k": 4, "lr": 1e-3, "l2": 1e-4},
        {"k": 4, "lr": 3e-3, "l2": 1e-4},
        {"k": 8, "lr": 1e-3, "l2": 1e-4},
        {"k": 8, "lr": 3e-3, "l2": 1e-4},
        {"k": 16, "lr": 1e-3, "l2": 1e-4},
        {"k": 16, "lr": 3e-3, "l2": 1e-4},
    ]
    best_acc = -1
    best_cfg = None
    best_state = None  # (bias, W, V, mean, std)

    for cfg in grid:
        k = cfg["k"]
        lr = cfg["lr"]
        l2 = cfg["l2"]
        # Normalize on train_size portion
        X_tr, mean, std = normalize(X_train_bytes)
        X_te, _, _ = normalize(X_tune_bytes, mean, std)
        n_tr = X_tr.shape[0]

        # Initialize parameters
        rng = np.random.default_rng(SEED + hash((k, lr, l2)) % 2**32)
        scale = math.sqrt(6.0 / d)
        bias = np.zeros(C, np.float32)
        W = (rng.uniform(-1, 1, (C, d)) * scale).astype(np.float32)
        V = (rng.uniform(-1, 1, (C, d, k)) * scale).astype(np.float32)
        params = [bias, W, V]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0

        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
        for _ in range(epochs):
            order = rng.permutation(n_tr)
            for s in range(0, n_tr, BATCH):
                idx = order[s:s + BATCH]
                x = X_tr[idx].astype(np.float32)  # (b, d)
                yy = y_train[idx]
                b = len(yy)

                # Forward
                linear = x @ W.T + bias  # (b, C)
                quad = np.zeros((b, C), np.float32)
                for f in range(k):
                    Vf = V[:, :, f]  # (C, d)
                    Af = x @ Vf.T    # (b, C)
                    quad += Af * Af
                scores = linear + quad

                # Softmax gradient
                scores -= scores.max(axis=1, keepdims=True)
                exp_scores = np.exp(scores)
                probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
                probs[np.arange(b), yy] -= 1.0
                grad_scores = (probs / b).astype(np.float32)  # (b, C)

                # Gradients
                grad_bias = grad_scores.sum(axis=0)  # (C,)
                grad_W = grad_scores.T @ x + l2 * W  # (C, d)
                grad_V = np.zeros_like(V)
                for f in range(k):
                    Vf = V[:, :, f]
                    Af = x @ Vf.T
                    # dL/dVf = 2 * (grad_scores * Af).T @ x
                    grad_V[:, :, f] = 2.0 * (grad_scores * Af).T @ x + l2 * Vf

                grads = [grad_bias, grad_W, grad_V]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Evaluate on tuning split
        x_te = X_te.astype(np.float32)
        linear = x_te @ W.T + bias
        quad = np.zeros((x_te.shape[0], C), np.float32)
        for f in range(k):
            Vf = V[:, :, f]
            Af = x_te @ Vf.T
            quad += Af * Af
        scores = linear + quad
        preds = scores.argmax(axis=1)
        acc = (preds == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_state = (bias.copy(), W.copy(), V.copy(), mean.copy(), std.copy())

    # Retrain on full data with best config
    cfg = best_cfg
    k = cfg["k"]
    lr = cfg["lr"]
    l2 = cfg["l2"]
    X_full, mean, std = normalize(X_bytes)
    n_full = X_full.shape[0]

    rng = np.random.default_rng(SEED + hash((k, lr, l2)) % 2**32)
    scale = math.sqrt(6.0 / d)
    bias = np.zeros(C, np.float32)
    W = (rng.uniform(-1, 1, (C, d)) * scale).astype(np.float32)
    V = (rng.uniform(-1, 1, (C, d, k)) * scale).astype(np.float32)
    params = [bias, W, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_full))
    for _ in range(epochs):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            x = X_full[idx].astype(np.float32)
            yy = y[idx]
            b = len(yy)

            linear = x @ W.T + bias
            quad = np.zeros((b, C), np.float32)
            for f in range(k):
                Vf = V[:, :, f]
                Af = x @ Vf.T
                quad += Af * Af
            scores = linear + quad

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_scores = (probs / b).astype(np.float32)

            grad_bias = grad_scores.sum(axis=0)
            grad_W = grad_scores.T @ x + l2 * W
            grad_V = np.zeros_like(V)
            for f in range(k):
                Vf = V[:, :, f]
                Af = x @ Vf.T
                grad_V[:, :, f] = 2.0 * (grad_scores * Af).T @ x + l2 * Vf

            grads = [grad_bias, grad_W, grad_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Format: magic, d, k, C, mean[d], std[d], then per class: bias, W[d], V[d][k]
    out = struct.pack("<4i", MAGIC, d, k, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    for c in range(C):
        out += struct.pack("<f", bias[c])
        out += W[c].astype("<f4").tobytes()
        out += V[c].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine degree 2 (label-fm2) inference.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (uint8). Output: one byte class (argmax).
 * Weights format: int32 magic(0x464D3231), d, k, C; float32 mean[d], std[d];
 *   per class: float32 bias, W[d], V[d][k] (row-major). */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (2L * d + (long)C * (1L + d + (long)d * k));
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *cls  = std + d;  // per-class params start

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *linear = malloc(sizeof(float) * C);
    float *quad   = malloc(sizeof(float) * C);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Initialize scores with bias
        for (int c = 0; c < C; c++) {
            const float *params = cls + (long)c * (1 + d + d * k);
            scores[c] = params[0];  // bias
        }

        // Linear part
        for (int c = 0; c < C; c++) {
            const float *params = cls + (long)c * (1 + d + d * k);
            const float *W = params + 1;
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += xnorm[j] * W[j];
            linear[c] = sum;
        }

        // Quadratic part: sum_f (V_f^T x)^2
        for (int c = 0; c < C; c++) quad[c] = 0.0f;
        for (int f = 0; f < k; f++) {
            for (int c = 0; c < C; c++) {
                const float *params = cls + (long)c * (1 + d + d * k);
                const float *Vf = params + 1 + d + (long)f * d;
                float sum = 0.0f;
                for (int j = 0; j < d; j++) sum += xnorm[j] * Vf[j];
                quad[c] += sum * sum;
            }
        }

        // Combine and argmax
        unsigned char best = 0;
        float best_score = -1e30f;
        for (int c = 0; c < C; c++) {
            scores[c] += linear[c] + quad[c];
            if (scores[c] > best_score) {
                best_score = scores[c];
                best = (unsigned char)c;
            }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```