```hypothesis
Family: label-gam (Generalized Additive Model with per-pixel lookup tables).
Why: Optdigits pixels are ordinal 0–16 but exhibit non-linear effects (e.g., saturation); per-pixel non-linear functions capture this better than linear z-scoring, while inference remains a fast lookup-table accumulation (same O(d·C) cost as label-linear).
Failure: If dev accuracy ≤ 0.9613 (label-linear) or inference cost exceeds label-linear.
```

```python
"""Generalized Additive Model for label tasks with fixed-size byte items.
Each input byte gets a learned 256→C lookup table (ordinal treated as categorical).
Hyperparameters chosen on last 20% of train.in (file order), then trained on all.
Weights format: magic 0x47414D31 (GAM1), d, H=0, C; float32 T[d][256][C], b1[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
TUNE_EPOCHS = 30
LR_GRID = [1e-2, 3e-3, 1e-3]
L2_GRID = [1e-3, 1e-4, 1e-5]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encoding(X, types):
    """Return list of encoding matrices E_j (256 x V_j) for each feature."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j]
        if t == "ordinal":
            # treat as categorical: one-hot over observed values
            vals = np.unique(v)
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
        else:
            vals = np.unique(v)
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc

def encode(X, enc):
    """X (n, d) -> Z (n, sum V_j) by concatenating E_j[X[:,j]]."""
    parts = [E[X[:, j]] for j, E in enumerate(enc)]
    return np.concatenate(parts, axis=1).astype(np.float32)

def train_loop(Z, y, C, lr, l2, epochs, batch, seed):
    n, k = Z.shape
    rng = np.random.default_rng(seed)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            G = (P / len(yy)).astype(np.float32)
            gradW = z.T @ G + l2 * W
            gradb = G.sum(axis=0)
            t += 1
            # Adam
            for param, grad, m, v in [(W, gradW, mW, vW), (b, gradb, mb, vb)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b

def accuracy(Z, y, W, b):
    S = Z @ W + b
    pred = S.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    n_all = len(X_all)
    split = int(n_all * 0.8)
    # Tuning split: last 20% in file order
    X_tr, X_val = X_all[:split], X_all[split:]
    y_tr, y_val = y_all[:split], y_all[split:]

    # Build encoding on training part only
    enc_tr = build_encoding(X_tr, types)
    Z_tr = encode(X_tr, enc_tr)
    Z_val = encode(X_val, enc_tr)

    best_acc, best_lr, best_l2 = -1, LR_GRID[0], L2_GRID[0]
    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_loop(Z_tr, y_tr, C, lr, l2, TUNE_EPOCHS, BATCH, SEED)
            acc = accuracy(Z_val, y_val, W, b)
            if acc > best_acc:
                best_acc, best_lr, best_l2 = acc, lr, l2

    # Final training on all data with best hyperparameters
    enc_all = build_encoding(X_all, types)
    Z_all = encode(X_all, enc_all)
    W, b = train_loop(Z_all, y_all, C, best_lr, best_l2, MAX_EPOCHS, BATCH, SEED)

    # Build per-feature lookup tables T[j][v][c] = E_j[v] @ W[offset:offset+V_j, c]
    d = X_all.shape[1]
    T = np.zeros((d, 256, C), dtype=np.float32)
    off = 0
    for j, E in enumerate(enc_all):
        V = E.shape[1]
        T[j] = E @ W[off:off + V]
        off += V

    # Write weights.bin
    magic = 0x47414D31  # GAM1
    out = struct.pack("<4i", magic, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* GAM family (per-pixel lookup tables) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format: int32 magic=0x47414D31, d, H=0, C; float32 T[d][256][C], b1[C]. */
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
    if (nw < 16 || hd[0] != 0x47414D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C < 1 || C > 256) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16 + 4L * d * 256 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) sc[c] = b1[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) sc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```