```hypothesis
Family: label-mlp8 (one hidden layer of 8 ReLU units with per-byte embedding tables).
Why: The 8x8 optdigits pixels are ordinal 0..16; a tiny non-linear layer can capture pixel interactions
that a linear model misses, while staying cheaper than label-mlp16 (8 vs 16 hidden units).
The per-byte embedding tables make inference a fast gather-add (64*8 + 8*10 mul-adds).
Failure: If dev accuracy ≤ 0.9613 (label-linear) or instructions/item ≥ 5058 (label-linear cost).
```

```python
"""label-mlp8: one hidden layer of 8 ReLU units with per-byte embedding tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Tunes lr, L2, batch, epochs on last 20% of train.in (file order), then retrains on all train."""
import json, math, struct, sys

import numpy as np

SEED = 1
H = 8  # fixed hidden size

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode(card, X):
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    return Z, enc

def train_step(Z, y, params, state, LR, L2, BATCH, rng, t):
    n = Z.shape[0]
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s + BATCH]
        z, yy = Z[idx], y[idx]
        # forward
        a = z @ params[0] + params[1]          # (B, H)
        h = np.maximum(a, 0)                   # ReLU
        logits = h @ params[2] + params[3]     # (B, C)
        # softmax + cross-entropy gradient
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        g = (probs / len(yy)).astype(np.float32)   # (B, C)
        # backprop
        gh = g @ params[2].T * (a > 0)             # (B, H)
        grads = [
            z.T @ gh + L2 * params[0],             # W1
            gh.sum(0),                             # b1
            h.T @ g + L2 * params[2],              # W2
            g.sum(0),                              # b2
        ]
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return t

def accuracy(Z, y, params):
    a = Z @ params[0] + params[1]
    h = np.maximum(a, 0)
    logits = h @ params[2] + params[3]
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # split: last 20% for tuning
    split = int(n * 0.8)
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]

    Z_tr, enc = encode(card, X_tr)
    Z_tune, _ = encode(card, X_tune)

    # hyperparameter grid
    grid = [
        (3e-3, 1e-4, 64, 100),
        (1e-3, 1e-4, 64, 100),
        (3e-3, 3e-4, 64, 100),
        (3e-3, 1e-4, 32, 100),
        (1e-3, 1e-4, 32, 100),
    ]
    best_acc, best_hp, best_params = -1, None, None
    rng_base = np.random.default_rng(SEED)

    for LR, L2, BATCH, MAX_EPOCHS in grid:
        rng = np.random.default_rng(SEED)  # same init for each hp
        k = Z_tr.shape[1]
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        for _ in range(min(MAX_EPOCHS, math.ceil(600000 / len(Z_tr)))):
            t = train_step(Z_tr, y_tr, params, state, LR, L2, BATCH, rng, t)
        acc = accuracy(Z_tune, y_tune, params)
        if acc > best_acc:
            best_acc, best_hp, best_params = acc, (LR, L2, BATCH, MAX_EPOCHS), [p.copy() for p in params]

    # retrain on full data with best hp
    LR, L2, BATCH, MAX_EPOCHS = best_hp
    Z_full, enc = encode(card, X)
    rng = np.random.default_rng(SEED)
    k = Z_full.shape[1]
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(600000 / len(Z_full)))):
        t = train_step(Z_full, y, params, state, LR, L2, BATCH, rng, t)

    # build per-byte tables T[d][256][H]
    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ params[0][off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]

    # pack weights: magic, d, H, C; T (d*256*H floats), b1 (H), W2 (H*C), b2 (C)
    d = X.shape[1]
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += np.stack(T).astype("<f4").tobytes()
    out += params[1].astype("<f4").tobytes()   # b1
    out += params[2].astype("<f4").tobytes()   # W2
    out += params[3].astype("<f4").tobytes()   # b2
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-mlp8 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class index.
 * Weights format: magic 0x54424C31, int32 d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 8) { fprintf(stderr, "expected H=8\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int u = 0; u < H; u++) h[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int u = 0; u < H; u++) h[u] += t[u];
        }
        for (int u = 0; u < H; u++) if (h[u] < 0.0f) h[u] = 0.0f;  // ReLU
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = h[u];
            for (int c = 0; c < C; c++) s[c] += hu * W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```