```hypothesis
Family: label-embed-mlp. Uses learned per-position byte embeddings (size 8) concatenated and fed through a one-hidden-layer ReLU MLP (hidden size 64). This captures positional interactions better than linear models while keeping inference fast (small embeddings, single matmul). If dev accuracy ≤ 0.3375 (label-linear) or instructions/item exceed ~15000, the approach fails.
```

```python
"""label-embed-mlp: per-position byte embeddings + one hidden ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split
GRID = [
    {"E": 4, "H": 32, "lr": 3e-3, "epochs": 30},
    {"E": 4, "H": 64, "lr": 3e-3, "epochs": 30},
    {"E": 8, "H": 32, "lr": 3e-3, "epochs": 30},
    {"E": 8, "H": 64, "lr": 1e-3, "epochs": 40},
]
SEED = 1
L2 = 1e-5
BATCH = 128
VAL_FRAC = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_val_split(X, y, val_frac):
    n = X.shape[0]
    val_n = int(n * val_frac)
    return X[:-val_n], y[:-val_n], X[-val_n:], y[-val_n:]

def init_params(d, E, H, C, rng):
    # embeddings: [d, 256, E]
    emb = rng.normal(0, 0.01, (d, 256, E)).astype(np.float32)
    # W1: [d*E, H], b1: [H]
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: [H, C], b2: [C]
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2

def forward(emb, W1, b1, W2, b2, X_batch):
    # X_batch: [B, d] uint8
    B, d = X_batch.shape
    E = emb.shape[2]
    # gather embeddings
    flat_emb = emb.reshape(d * 256, E)  # [d*256, E]
    idx = (np.arange(d) * 256 + X_batch.T).T  # [B, d]
    x_emb = flat_emb[idx.reshape(-1)].reshape(B, d * E)  # [B, d*E]
    # hidden layer
    h = x_emb @ W1 + b1
    h = np.maximum(h, 0)
    # output
    logits = h @ W2 + b2
    return logits, h, x_emb

def loss_and_grad(logits, y, h, x_emb, emb, W1, W2, L2):
    B = logits.shape[0]
    # softmax + cross entropy
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    probs /= B
    # grads
    grad_W2 = h.T @ probs + L2 * W2
    grad_b2 = probs.sum(axis=0)
    grad_h = probs @ W2.T
    grad_h[h <= 0] = 0
    grad_W1 = x_emb.T @ grad_h + L2 * W1
    grad_b1 = grad_h.sum(axis=0)
    # embedding grads
    grad_x_emb = grad_h @ W1.T  # [B, d*E]
    d, E = emb.shape[0], emb.shape[2]
    grad_emb = np.zeros_like(emb)
    # accumulate gradients per position and byte value
    # grad_x_emb is [B, d*E]; we need to add to grad_emb[pos, byte, :]
    for pos in range(d):
        bytes_pos = X_batch[:, pos]  # [B]
        for e in range(E):
            np.add.at(grad_emb[pos, :, e], bytes_pos, grad_x_emb[:, pos * E + e])
    grad_emb += L2 * emb
    return grad_emb, grad_W1, grad_b1, grad_W2, grad_b2

def evaluate(emb, W1, b1, W2, b2, X, y):
    logits, _, _ = forward(emb, W1, b1, W2, b2, X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X_tr, y_tr, X_val, y_val, d, C, cfg, rng):
    E, H, lr, epochs = cfg["E"], cfg["H"], cfg["lr"], cfg["epochs"]
    emb, W1, b1, W2, b2 = init_params(d, E, H, C, rng)
    n = X_tr.shape[0]
    # Adam state
    params = [emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val = -1
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, h, x_emb = forward(emb, W1, b1, W2, b2, Xb)
            grads = loss_and_grad(logits, yb, h, x_emb, emb, W1, W2, L2)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
        val_acc = evaluate(emb, W1, b1, W2, b2, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    # split
    X_tr, y_tr, X_val, y_val = train_val_split(X, y, VAL_FRAC)
    rng = np.random.default_rng(SEED)
    best_cfg = None
    best_val_acc = -1
    best_params = None
    for cfg in GRID:
        # deterministic per config
        cfg_rng = np.random.default_rng(SEED + hash(str(cfg)) % 2**32)
        params, val_acc = train_model(X_tr, y_tr, X_val, y_val, d, C, cfg, cfg_rng)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_cfg = cfg
            best_params = params
    # retrain on full data with best config
    full_rng = np.random.default_rng(SEED + 12345)
    final_params, _ = train_model(X, y, X[:1], y[:1], d, C, best_cfg, full_rng)  # dummy val
    emb, W1, b1, W2, b2 = final_params
    E, H = best_cfg["E"], best_cfg["H"]
    # pack weights: magic, d, E, H, C
    magic = 0x454D424C  # "LMBE" in little endian
    header = struct.pack("<5i", magic, d, E, H, C)
    # embeddings: [d, 256, E] -> flat
    emb_flat = emb.transpose(0, 1, 2).reshape(-1).astype("<f4")
    W1_flat = W1.astype("<f4").ravel()
    b1_flat = b1.astype("<f4")
    W2_flat = W2.astype("<f4").ravel()
    b2_flat = b2.astype("<f4")
    out = header + emb_flat.tobytes() + W1_flat.tobytes() + b1_flat.tobytes() + W2_flat.tobytes() + b2_flat.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp inference: ./infer weights.bin in.rec N
 * Input: 16-byte records. Output: 1-byte class index per record. */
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
    long expected = 20 + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(sizeof(float) * d * E);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // gather embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(x_emb + j * E, e, sizeof(float) * E);
        }
        // hidden layer: h = ReLU(x_emb * W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += x_emb[v] * W1[(long)v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        // output logits
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```