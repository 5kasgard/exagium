```hypothesis
Family: label-mlp-tuned (one-hidden-layer MLP with hidden size chosen on the tuning split).
Why: Optdigits has non-linear structure; label-linear (H=0) underfits (0.9613), while label-mlp16 (H=16) reaches 0.9770. Tuning H in {16,32,64} on the last 20% of train.in should find a better capacity trade-off, potentially beating both.
Failure: If dev accuracy ≤ 0.9613 (label-linear) or not significantly above 0.9770 (label-mlp16), the tuning adds no value.
```

```python
"""label-mlp-tuned: one-hidden-layer MLP with hidden size tuned on the last 20% of train.in.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports weights in the same format as label-linear (magic 0x54424C31, d, H, C, then T, b1, W2, b2)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
SEED = 1
LR_GRID = [1e-3, 3e-3]
H_GRID = [16, 32, 64]
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
TUNE_EPOCHS = 20  # epochs for grid search
TUNE_FRACTION = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_features(X, types):
    """Return list of encoding matrices (256 x dim_j) and total encoded dim k."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def apply_encoding(X, enc):
    """X (n, d) -> Z (n, k) using precomputed encoding matrices."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def softmax_grad(logits, y):
    """Return gradient of cross-entropy w.r.t logits."""
    S = logits - logits.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    P[np.arange(len(y)), y] -= 1.0
    return (P / len(y)).astype(np.float32)


def train_mlp(Z, y, H, C, lr, l2, batch, epochs, rng, W1_init=None, b1_init=None, W2_init=None, b2_init=None):
    """Train MLP with one ReLU hidden layer. Returns (W1, b1, W2, b2)."""
    n, k = Z.shape
    if H:
        if W1_init is None:
            W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
            b1 = np.zeros(H, np.float32)
        else:
            W1, b1 = W1_init, b1_init
        if W2_init is None:
            W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
            b2 = np.zeros(C, np.float32)
        else:
            W2, b2 = W2_init, b2_init
        params = [W1, b1, W2, b2]
    else:
        raise ValueError("H must be >0 for this family")
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = softmax_grad(h @ W2 + b2, yy)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + l2 * W1, gh.sum(0), h.T @ g + l2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W1, b1, W2, b2


def evaluate(Z, y, W1, b1, W2, b2):
    """Return accuracy on given data."""
    a = Z @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def build_lookup_tables(enc, W1, H):
    """Build T (d, 256, W) as in label-linear."""
    d = len(enc)
    W = H
    T = []
    off = 0
    for E in enc:
        dim = E.shape[1]
        T.append((E.astype(np.float32) @ W1[off:off + dim]).astype(np.float32))
        off += dim
    return np.stack(T)  # (d, 256, W)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    types = card["input"]["types"]

    n = len(X)
    split = int(n * (1 - TUNE_FRACTION))
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    # Grid search on tuning split
    best_acc = -1.0
    best_H = H_GRID[0]
    best_lr = LR_GRID[0]
    best_enc = None
    best_W1 = best_b1 = best_W2 = best_b2 = None

    base_rng = np.random.default_rng(SEED)
    for H in H_GRID:
        for lr in LR_GRID:
            # Use a deterministic seed derived from base seed and hyperparameters
            rng = np.random.default_rng(base_rng.integers(2**32))
            # Encode on training split only
            enc = encode_features(X_train, types)
            Z_train = apply_encoding(X_train, enc)
            Z_tune = apply_encoding(X_tune, enc)
            # Train for TUNE_EPOCHS
            W1, b1, W2, b2 = train_mlp(Z_train, y_train, H, C, lr, L2, BATCH, TUNE_EPOCHS, rng)
            acc = evaluate(Z_tune, y_tune, W1, b1, W2, b2)
            if acc > best_acc:
                best_acc = acc
                best_H = H
                best_lr = lr
                best_enc = enc
                best_W1, best_b1, best_W2, best_b2 = W1, b1, W2, b2

    # Retrain on full data with best hyperparameters
    rng = np.random.default_rng(base_rng.integers(2**32))
    enc = encode_features(X, types)
    Z = apply_encoding(X, enc)
    W1, b1, W2, b2 = train_mlp(Z, y, best_H, C, best_lr, L2, BATCH,
                               min(MAX_EPOCHS, math.ceil(SAMPLES / n)), rng,
                               W1_init=best_W1, b1_init=best_b1,
                               W2_init=best_W2, b2_init=best_b2)

    # Build lookup tables for inference
    T = build_lookup_tables(enc, W1, best_H)  # (d, 256, W)

    # Write weights.bin exactly as label-linear format
    out = struct.pack("<4i", 0x54424C31, d, best_H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```