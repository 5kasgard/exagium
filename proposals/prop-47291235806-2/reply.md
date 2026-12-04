```hypothesis
Family: label-fm (factorization machine). Adds low-rank pairwise interactions to a linear model, capturing feature interactions crucial for tabular data like Adult. With rank k=8, it should beat label-linear (0.8524) on dev accuracy while keeping inference cost low (O(d·k) per item). Failure: dev accuracy ≤ label-linear or inference cost ≥ 2× label-linear.
```

```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Grid-searches rank k and learning rate on last 20% of train.in, then trains on all data.
Exports: magic 0x464D3100, d, k, bias, linear[d*256], embed[d*256*k] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (grid searched on tuning split)
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
L2 = 1e-4
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
GRID_K = [4, 8, 16]
GRID_LR = [1e-3, 3e-3]
TUNE_EPOCHS = 10  # quick epochs for grid search

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_forward(X, bias, linear, embed, d, k):
    """X: (n, d) uint8. Returns logits (n,)."""
    n = X.shape[0]
    # linear part
    lin = bias + np.sum(linear[np.arange(d) * 256 + X.T], axis=0)  # (n,)
    # interaction part
    # embed shape: (d, 256, k) -> we gather to (n, d, k)
    V = embed[np.arange(d) * 256 + X.T]  # (d, n, k) -> transpose to (n, d, k)
    V = V.transpose(1, 0, 2)
    sum_V = np.sum(V, axis=1)                 # (n, k)
    sum_V_sq = np.sum(V * V, axis=1)          # (n, k)
    inter = 0.5 * np.sum(sum_V * sum_V - sum_V_sq, axis=1)  # (n,)
    return lin + inter

def train_fm(X, y, bias, linear, embed, lr, epochs, rng):
    """In-place Adam update. Returns final params."""
    n, d, k = X.shape[0], linear.shape[0] // 256, embed.shape[0] // (256 * embed.shape[2]) if embed.ndim==3 else 0
    # Flatten params for Adam
    params = [bias.reshape(1), linear, embed.reshape(-1)]
    shapes = [p.shape for p in params]
    flat = np.concatenate([p.ravel() for p in params])
    m = np.zeros_like(flat)
    v = np.zeros_like(flat)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xi, yi = X[idx], y[idx]
            # Forward
            logits = fm_forward(Xi, bias, linear, embed, d, k)
            p = sigmoid(logits)
            grad_logits = (p - yi).astype(np.float32)  # (batch,)
            # Gradients
            # bias
            g_bias = np.array([grad_logits.mean()], dtype=np.float32)
            # linear: d*256
            g_linear = np.zeros_like(linear)
            for i in range(d):
                vals = Xi[:, i]
                np.add.at(g_linear, i*256 + vals, grad_logits)
            g_linear /= len(yi)
            g_linear += L2 * linear
            # embed: d*256*k
            g_embed = np.zeros_like(embed)
            # Compute sum_V for each sample
            V = embed[np.arange(d)*256 + Xi.T].transpose(1,0,2)  # (batch, d, k)
            sum_V = np.sum(V, axis=1)  # (batch, k)
            # Gradient wrt V: for each feature i, grad = grad_logits * (sum_V - V_i)
            for i in range(d):
                Vi = V[:, i, :]  # (batch, k)
                g_Vi = grad_logits[:, None] * (sum_V - Vi)  # (batch, k)
                # Accumulate into g_embed
                idxs = i*256 + Xi[:, i]
                np.add.at(g_embed, idxs, g_Vi)
            g_embed /= len(yi)
            g_embed += L2 * embed
            # Adam step
            t += 1
            flat_grad = np.concatenate([g_bias.ravel(), g_linear.ravel(), g_embed.ravel()])
            m = BETA1 * m + (1 - BETA1) * flat_grad
            v = BETA2 * v + (1 - BETA2) * flat_grad * flat_grad
            m_hat = m / (1 - BETA1 ** t)
            v_hat = v / (1 - BETA2 ** t)
            flat -= lr * m_hat / (np.sqrt(v_hat) + EPS)
            # Unpack back
            off = 0
            for i, p in enumerate(params):
                sz = p.size
                p[:] = flat[off:off+sz].reshape(shapes[i])
                off += sz
    return bias, linear, embed

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_cfg = None
    best_params = None
    for k in GRID_K:
        for lr in GRID_LR:
            # Initialize
            bias = np.zeros(1, dtype=np.float32)
            linear = np.zeros(d * 256, dtype=np.float32)
            embed = (rng.uniform(-1, 1, (d * 256 * k)) * math.sqrt(6.0 / (256 * k))).astype(np.float32).reshape(d, 256, k)
            # Train on tuning split
            bias, linear, embed = train_fm(X_tr, y_tr, bias, linear, embed, lr, TUNE_EPOCHS, rng)
            # Evaluate
            logits = fm_forward(X_val, bias, linear, embed, d, k)
            preds = (logits > 0).astype(np.int64)
            acc = (preds == y_val).mean()
            if acc > best_acc:
                best_acc = acc
                best_cfg = (k, lr)
                best_params = (bias.copy(), linear.copy(), embed.copy())
    print(f"Best config: k={best_cfg[0]}, lr={best_cfg[1]}, val_acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on full data with best config
    k, lr = best_cfg
    bias, linear, embed = best_params
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    bias, linear, embed = train_fm(X, y, bias, linear, embed, lr, epochs, rng)
    # Write weights
    out = struct.pack("<4i", 0x464D3100, d, k, C)  # magic, d, k, C
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class (0 or 1).
 * Weights format: magic(0x464D3100), d, k, C, bias, linear[d*256], embed[d*256*k] (all float32 LE). */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || k <= 0 || k > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *embed = linear + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * k);
    float *sum_V_sq = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t reclen; const unsigned char *xi = next_rec(x, nx, &pos, &reclen);
        if ((int)reclen != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, reclen, d); return 3; }
        // Linear part
        float score = bias[0];
        for (int j = 0; j < d; j++) score += linear[(long)j * 256 + xi[j]];
        // Interaction part
        memset(sum_V, 0, sizeof(float) * k);
        memset(sum_V_sq, 0, sizeof(float) * k);
        for (int j = 0; j < d; j++) {
            const float *v = embed + ((long)j * 256 + xi[j]) * k;
            for (int u = 0; u < k; u++) {
                float val = v[u];
                sum_V[u] += val;
                sum_V_sq[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < k; u++) inter += sum_V[u] * sum_V[u] - sum_V_sq[u];
        score += 0.5f * inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```