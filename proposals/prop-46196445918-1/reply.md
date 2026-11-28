```hypothesis
Propose "label-mlp32": a one-hidden-layer MLP with 32 ReLU units, trained with Adam on per-feature z-scored lookup tables. The 8x8 digit data benefits from non-linear feature combinations; a small hidden layer captures this while the table-based inference stays fast. If dev accuracy ≤ 0.965 or inference cost exceeds label-linear by >20%, the family does not justify its complexity.
```
```python
"""label-mlp32: one-hidden-layer MLP (32 ReLU units) for fixed-byte label tasks.
Train: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (file order), then retrain on all.
Exported weights: magic 0x4D4C5031, d, H=32, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 32
SEED = 1
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3, 1e-2]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
TUNE_EPOCHS = 30  # fewer epochs for tuning speed

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def make_encoders(X, types):
    """Return list of encoding matrices (256, dim) for each feature."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])  # (256,1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc

def encode_batch(X, enc):
    """X: (n,d) uint8 -> Z: (n, k) float32 concatenated encodings."""
    n, d = X.shape
    parts = []
    for j in range(d):
        parts.append(enc[j][X[:, j]])  # (n, dim_j)
    return np.concatenate(parts, axis=1).astype(np.float32)

def init_params(k, H, C, rng):
    """Xavier init for two-layer net."""
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return [W1, b1, W2, b2]

def adam_step(params, grads, state, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, gr) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= beta1; m += (1 - beta1) * gr
        v *= beta2; v += (1 - beta2) * gr * gr
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def softmax_grad(logits, y):
    """logits: (n,C), y: (n,) -> grad: (n,C) float32"""
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return (probs / n).astype(np.float32)

def train_epoch(Z, y, params, state, lr, l2, batch, rng, t0):
    n = Z.shape[0]
    order = rng.permutation(n)
    t = t0
    for s in range(0, n, batch):
        idx = order[s:s + batch]
        z, yy = Z[idx], y[idx]
        W1, b1, W2, b2 = params
        # forward
        a = z @ W1 + b1          # (batch, H)
        h = np.maximum(a, 0)     # ReLU
        logits = h @ W2 + b2     # (batch, C)
        # backward
        g = softmax_grad(logits, yy)                 # (batch, C)
        grad_W2 = h.T @ g + l2 * W2                  # (H, C)
        grad_b2 = g.sum(axis=0)                      # (C,)
        gh = g @ W2.T * (a > 0)                      # (batch, H)
        grad_W1 = z.T @ gh + l2 * W1                 # (k, H)
        grad_b1 = gh.sum(axis=0)                     # (H,)
        grads = [grad_W1, grad_b1, grad_W2, grad_b2]
        t += 1
        adam_step(params, grads, state, t, lr)
    return t

def evaluate(Z, y, params):
    W1, b1, W2, b2 = params
    a = Z @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X_tr, y_tr, X_val, y_val, enc, lr, l2, epochs, H, C, rng):
    k = sum(e.shape[1] for e in enc)
    Z_tr = encode_batch(X_tr, enc)
    Z_val = encode_batch(X_val, enc)
    params = init_params(k, H, C, rng)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        t = train_epoch(Z_tr, y_tr, params, state, lr, l2, BATCH, rng, t)
    val_acc = evaluate(Z_val, y_val, params)
    return val_acc, params

def export_weights(enc, params, d, H, C, out_path):
    W1, b1, W2, b2 = params
    off = 0
    T_list = []
    for E in enc:
        dim = E.shape[1]
        T_list.append((E.astype(np.float32) @ W1[off:off + dim]).astype(np.float32))
        off += dim
    # T_list: d arrays of (256, H)
    magic = 0x4D4C5031  # "MLP1"
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4i", magic, d, H, C))
        for j in range(d):
            f.write(T_list[j].tobytes())  # (256, H) row-major
        f.write(b1.astype("<f4").tobytes())
        f.write(W2.astype("<f4").tobytes())  # (H, C) row-major
        f.write(b2.astype("<f4").tobytes())

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    # tuning split: last 20% in file order
    split = int(0.8 * n_all)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]
    # hyperparameter search
    best_acc = -1.0
    best_params = None
    best_lr = best_l2 = None
    base_rng = np.random.default_rng(SEED)
    for lr in LR_GRID:
        for l2 in L2_GRID:
            # deterministic per trial
            trial_rng = np.random.default_rng(base_rng.integers(2**32))
            enc = make_encoders(X_tr, types)
            epochs = min(TUNE_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
            acc, params = train_model(X_tr, y_tr, X_val, y_val, enc, lr, l2, epochs, H, C, trial_rng)
            if acc > best_acc:
                best_acc, best_params, best_lr, best_l2 = acc, params, lr, l2
    # retrain on full data with best hyperparameters
    full_rng = np.random.default_rng(base_rng.integers(2**32))
    enc_full = make_encoders(X_all, types)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_all))
    _, final_params = train_model(X_all, y_all, X_all, y_all, enc_full, best_lr, best_l2, epochs, H, C, full_rng)
    export_weights(enc_full, final_params, d, H, C, sys.argv[4])

if __name__ == "__main__":
    main()
```
```c
/* label-mlp32 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0..9).
 * Weights format: magic 0x4D4C5031, int32 d, H=32, C=10;
 * float32 T[d][256][H], b1[H], W2[H][C], b2[C] (all little-endian). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || H != 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *h = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < H; u++) acc[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int u = 0; u < H; u++) acc[u] += t[u];
        }
        for (int u = 0; u < H; u++) h[u] = acc[u] > 0.0f ? acc[u] : 0.0f;
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            if (hu != 0.0f) {
                const float *w = W2 + (long)u * C;
                for (int c = 0; c < C; c++) s[c] += hu * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(acc); free(h); free(s);
    return 0;
}
```