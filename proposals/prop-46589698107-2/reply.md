```hypothesis
Factorized linear model (embedding model): each of the 16 context positions has a 256×D embedding table, and each of the 65 classes has a D-dimensional vector. The score for a class is the dot product of the summed context embeddings with the class vector. This low-rank factorization (D ≪ 256) reduces parameters from 266k to ~66k (for D=16), capturing similarities between bytes and classes while regularizing heavily. It should beat the full linear model on this character-level task where local patterns and byte similarities matter. If it fails to beat label-linear, it indicates the task doesn't benefit from low-rank structure or that the linear model's per-position/per-byte freedom is already optimal for 16-byte context.
```

```python
"""Factorized linear model (embedding model) for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all train.
Weights format: int32 magic=0x46414354, d, D, C; float32 E[d][256][D]; float32 V[C][D]."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split
D_GRID = [8, 16, 32]
LR_GRID = [0.03, 0.1, 0.3]
SEARCH_EPOCHS = 5
FINAL_EPOCHS = 30
BATCH = 64
L2 = 1e-4
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, D, lr, epochs, seed):
    n, d = X.shape
    C = 65
    rng = np.random.default_rng(seed)
    # Xavier-like initialization
    scale = 1.0 / math.sqrt(D)
    E = rng.normal(0, scale, size=(d, 256, D)).astype(np.float32)
    V = rng.normal(0, scale, size=(C, D)).astype(np.float32)
    # Adam state
    mE = np.zeros_like(E); vE = np.zeros_like(E)
    mV = np.zeros_like(V); vV = np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)
            # Forward: sum embeddings
            summed_E = np.zeros((B, D), dtype=np.float32)
            for j in range(d):
                summed_E += E[j, xb[:, j], :]
            # Scores
            scores = summed_E @ V.T
            # Softmax
            max_scores = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - max_scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            # Gradient
            grad_scores = probs
            grad_scores[np.arange(B), yb] -= 1.0
            grad_scores /= B
            # Gradients for V and summed_E
            grad_V = grad_scores.T @ summed_E + L2 * V
            grad_summed_E = grad_scores @ V
            # Scatter to E
            grad_E = np.zeros_like(E)
            for j in range(d):
                np.add.at(grad_E[j], xb[:, j], grad_summed_E)
            grad_E += L2 * E
            # Adam update
            t += 1
            mE = beta1 * mE + (1 - beta1) * grad_E
            vE = beta2 * vE + (1 - beta2) * grad_E * grad_E
            mE_hat = mE / (1 - beta1 ** t)
            vE_hat = vE / (1 - beta2 ** t)
            E -= lr * mE_hat / (np.sqrt(vE_hat) + eps)
            mV = beta1 * mV + (1 - beta1) * grad_V
            vV = beta2 * vV + (1 - beta2) * grad_V * grad_V
            mV_hat = mV / (1 - beta1 ** t)
            vV_hat = vV / (1 - beta2 ** t)
            V -= lr * mV_hat / (np.sqrt(vV_hat) + eps)
    return E, V

def evaluate(X, y, E, V):
    n, d = X.shape
    summed_E = np.zeros((n, E.shape[2]), dtype=np.float32)
    for j in range(d):
        summed_E += E[j, X[:, j], :]
    scores = summed_E @ V.T
    preds = scores.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    best_acc = -1.0
    best_D, best_lr = D_GRID[0], LR_GRID[0]
    for i, D in enumerate(D_GRID):
        for j, lr in enumerate(LR_GRID):
            seed = 1000 + i * len(LR_GRID) + j
            E, V = train_model(X_train, y_train, D, lr, SEARCH_EPOCHS, seed)
            acc = evaluate(X_val, y_val, E, V)
            if acc > best_acc:
                best_acc, best_D, best_lr = acc, D, lr

    # Final training on all data
    E, V = train_model(X, y, best_D, best_lr, FINAL_EPOCHS, SEED)

    # Write weights
    d, D, C = X.shape[1], best_D, card["classes"]
    magic = 0x46414354  # "FACT"
    header = struct.pack("<4i", magic, d, D, C)
    out = header + E.astype("<f4").tobytes() + V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorized linear model (embedding model) inference.
 * ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte class index.
 * Weights format: int32 magic=0x46414354, d, D, C; float32 E[d][256][D]; float32 V[C][D]. */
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
    if (nw < 16 || hd[0] != 0x46414354) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C != 65 || D <= 0 || D > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D + (long)C * D);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *V = E + (long)d * 256 * D;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(sum, 0, sizeof(float) * D);
        for (int j = 0; j < d; j++) {
            const float *e = E + ((long)j * 256 + xi[j]) * D;
            for (int u = 0; u < D; u++) sum[u] += e[u];
        }
        for (int c = 0; c < C; c++) {
            const float *vc = V + (long)c * D;
            float s = 0.0f;
            for (int u = 0; u < D; u++) s += sum[u] * vc[u];
            scores[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(sum); free(scores);
    return 0;
}
```