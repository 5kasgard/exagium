```hypothesis
We propose "label-embed-mlp": a position-specific character embedding layer followed by one ReLU hidden layer and a linear output layer. This architecture learns distributed representations of each byte position, capturing longer-range statistical dependencies that fixed-order n-grams miss, while remaining far cheaper than gradient-boosted trees. It should exceed Kneser-Ney's 0.5157 dev accuracy with moderate CPU cost. Failure would be dev accuracy ≤ 0.51 or instructions/item ≥ 200k.
```

```python
"""label-embed-mlp: position-specific embeddings + one ReLU layer for next-char prediction.
train.py: reads card.json, train.in, train.key; splits last 20% for tuning; grid-searches
(E, H, lr) on tuning split; retrains best config on full train; writes weights.bin.
Deterministic (seed 12345), single-threaded, stdlib+numpy only."""
import json, math, struct, sys, itertools

import numpy as np

# Fixed seed for overall reproducibility
MASTER_SEED = 12345

# Grid to search on the tuning split (last 20% of train.in in file order)
GRID = [
    {"E": 16, "H": 128, "lr": 1e-3},
    {"E": 16, "H": 256, "lr": 1e-3},
    {"E": 32, "H": 128, "lr": 1e-3},
    {"E": 32, "H": 256, "lr": 1e-3},
    {"E": 16, "H": 128, "lr": 3e-3},
    {"E": 16, "H": 256, "lr": 3e-3},
    {"E": 32, "H": 128, "lr": 3e-3},
    {"E": 32, "H": 256, "lr": 3e-3},
]

# Training hyperparameters (shared)
L2 = 1e-4
BATCH = 64
EPOCHS_TUNE = 10      # epochs for each grid configuration on train split
EPOCHS_FULL = 30      # epochs for final training on full data
SEED_INCR = 1000      # seed offset per grid config

MAGIC = 0x454D424C   # 'LBME' in little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def init_weights(d, E, H, C, rng):
    """Return dict of weight arrays (float32)."""
    # embeddings: [d, 256, E]
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    # W1: [d*E, H], b1: [H]
    fan_in = d * E
    W1 = (rng.uniform(-1, 1, (fan_in, H)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: [H, C], b2: [C]
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return {"emb": emb, "W1": W1, "b1": b1, "W2": W2, "b2": b2}


def forward(X, params, d, E, H, C):
    """X: (N, d) uint8. Returns logits (N, C) and hidden pre-activation for backward."""
    N = X.shape[0]
    # Embedding lookup and concatenation
    emb = params["emb"]  # (d, 256, E)
    # Vectorized: for each position, gather embeddings
    # Result shape (N, d, E) -> reshape to (N, d*E)
    emb_vec = emb[np.arange(d), X.T].transpose(1, 0, 2).reshape(N, d * E)
    # Hidden layer
    h_pre = emb_vec @ params["W1"] + params["b1"]          # (N, H)
    h = np.maximum(h_pre, 0, dtype=np.float32)             # ReLU
    # Output layer
    logits = h @ params["W2"] + params["b2"]               # (N, C)
    return logits, h_pre, h, emb_vec


def backward(X, y, logits, h_pre, h, emb_vec, params, d, E, H, C, L2):
    N = X.shape[0]
    # Softmax cross-entropy gradient
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    probs /= N
    # Output layer gradients
    gW2 = h.T @ probs + L2 * params["W2"]
    gb2 = probs.sum(axis=0)
    # Hidden layer gradients
    gh = probs @ params["W2"].T
    gh[h_pre <= 0] = 0.0          # ReLU derivative
    # Embedding concatenation gradients
    gW1 = emb_vec.T @ gh + L2 * params["W1"]
    gb1 = gh.sum(axis=0)
    # Embedding gradients: need to scatter gh @ W1^T back to positions
    # g_emb_vec = gh @ params["W1"].T   # (N, d*E)
    g_emb_vec = gh @ params["W1"].T
    g_emb = np.zeros_like(params["emb"])
    g_emb_vec_rs = g_emb_vec.reshape(N, d, E)
    for j in range(d):
        np.add.at(g_emb[j], X[:, j], g_emb_vec_rs[:, j, :])
    return {"emb": g_emb, "W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}


def adam_update(params, grads, state, t, lr):
    for key in params:
        m, v = state[key]
        g = grads[key]
        m *= 0.9; m += 0.1 * g
        v *= 0.999; v += 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        params[key] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def train_loop(X, y, d, E, H, C, lr, epochs, batch, L2, seed):
    rng = np.random.default_rng(seed)
    params = init_weights(d, E, H, C, rng)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    N = X.shape[0]
    t = 0
    for ep in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, batch):
            idx = order[s:s + batch]
            Xb, yb = X[idx], y[idx]
            logits, h_pre, h, emb_vec = forward(Xb, params, d, E, H, C)
            grads = backward(Xb, yb, logits, h_pre, h, emb_vec, params, d, E, H, C, L2)
            t += 1
            adam_update(params, grads, state, t, lr)
    return params


def evaluate(X, y, params, d, E, H, C):
    logits, _, _, _ = forward(X, params, d, E, H, C)
    pred = logits.argmax(axis=1)
    return accuracy(y, pred)


def pack_weights(d, E, H, C, params):
    """Serialize to bytes: magic, d, E, H, C, then embeddings, W1, b1, W2, b2 (all float32 LE)."""
    out = struct.pack("<5i", MAGIC, d, E, H, C)
    out += params["emb"].astype("<f4").tobytes()
    out += params["W1"].astype("<f4").tobytes()
    out += params["b1"].astype("<f4").tobytes()
    out += params["W2"].astype("<f4").tobytes()
    out += params["b2"].astype("<f4").tobytes()
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65

    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    N = X.shape[0]
    split = int(0.8 * N)
    X_train, y_train = X[:split], y[:split]
    X_valid, y_valid = X[split:], y[split:]

    best_acc = -1.0
    best_cfg = None
    best_params = None

    print("Tuning on validation split...", file=sys.stderr)
    for i, cfg in enumerate(GRID):
        E, H, lr = cfg["E"], cfg["H"], cfg["lr"]
        seed = MASTER_SEED + SEED_INCR * i
        params = train_loop(X_train, y_train, d, E, H, C, lr, EPOCHS_TUNE, BATCH, L2, seed)
        acc = evaluate(X_valid, y_valid, params, d, E, H, C)
        print(f"  cfg {i}: E={E} H={H} lr={lr:.0e} -> val acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params

    print(f"Best config: E={best_cfg['E']} H={best_cfg['H']} lr={best_cfg['lr']:.0e} (val acc={best_acc:.4f})", file=sys.stderr)

    # Retrain on full data with best config
    E, H, lr = best_cfg["E"], best_cfg["H"], best_cfg["lr"]
    final_seed = MASTER_SEED + 9999
    final_params = train_loop(X, y, d, E, H, C, lr, EPOCHS_FULL, BATCH, L2, final_seed)

    # Write weights.bin
    weights_bytes = pack_weights(d, E, H, C, final_params)
    open(sys.argv[4], "wb").write(weights_bytes)
    print(f"Written {len(weights_bytes)} bytes to {sys.argv[4]}", file=sys.stderr)


if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index (0..64).
 * Weights format (little-endian):
 *   int32 magic (0x454D424C), int32 d, int32 E, int32 H, int32 C
 *   float32 emb[d][256][E]
 *   float32 W1[d*E][H]
 *   float32 b1[H]
 *   float32 W2[H][C]
 *   float32 b2[C] */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected weight size in floats
    long exp_floats = (long)d * 256 * E + (long)d * E * H + H + (long)H * C + C;
    long exp_bytes = 20 + exp_floats * 4;
    if (nw != exp_bytes) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, exp_bytes); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1  = emb + (long)d * 256 * E;
    const float *b1  = W1 + (long)d * E * H;
    const float *W2  = b1 + H;
    const float *b2  = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *emb_sum = malloc(sizeof(float) * d * E);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            float *dest = emb_sum + j * E;
            for (int e_idx = 0; e_idx < E; e_idx++) dest[e_idx] = e[e_idx];
        }

        // Hidden layer: ReLU(emb_sum @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < d * E; idx++) sum += emb_sum[idx] * W1[(long)idx * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(hidden); free(logits); free(emb_sum);
    return 0;
}
```