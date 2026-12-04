```hypothesis
Family: label-mlp32 (one-hidden-layer MLP with 32 ReLU units, per-byte lookup tables).
Why: Optdigits pixels have local spatial correlations; a linear model cannot capture them. A small MLP adds non-linearity with minimal cost: the first layer is still a byte-wise lookup (like label-linear), then a 32-unit ReLU and a 32x10 matrix multiply. This should raise accuracy above label-linear's 0.9613 while keeping inference fast (only ~32 extra multiply-adds per item).
Failure condition: If dev accuracy does not exceed label-linear by at least 0.5% (i.e., < 0.966), the extra complexity is not justified.
```

```python
"""Table family MLP with one hidden layer (H=32 default, tuned) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: ordinal -> z-score per byte (mean/std on training split), then concatenated.
First layer weights folded into per-byte lookup tables T[d][256][W] (W=H if H>0 else C).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Hyperparameters (H, lr) chosen on last 20% of train.in (file order), then retrained on all data.
Exported format: magic 0x54424C31, d, H, C; float32 T[d][256][W], b1[W]; if H: W2[H][C], b2[C]."""
import json, math, struct, sys, hashlib

import numpy as np

SEED = 1
SAMPLES = 600000
MAX_EPOCHS = 100
BATCH = 64
L2 = 1e-4

# Hyperparameter grid for tuning
H_OPTIONS = [16, 32, 64]
LR_OPTIONS = [1e-3, 3e-3]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def encode_features(X, types, fit=True, stats=None):
    """X: (n, d) uint8. Returns (Z, enc_tables) where Z is (n, total_encoded_dim) float32,
    enc_tables is list of (256, encoded_dim) float32 for each byte."""
    n, d = X.shape
    enc_tables = []
    encoded_dim = 0
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            if fit:
                mu, sd = v.mean(), v.std() or 1.0
            else:
                mu, sd = stats[j]
            table = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]  # (256,1)
            enc_tables.append(table)
            encoded_dim += 1
        else:
            # categorical not present in optdigits, but keep for completeness
            if fit:
                vals = np.unique(X[:, j])
            else:
                vals = stats[j]
            table = np.zeros((256, len(vals)), np.float32)
            table[vals, np.arange(len(vals))] = 1.0
            enc_tables.append(table)
            encoded_dim += len(vals)
    # Build Z by concatenating tables for each byte
    Z = np.empty((n, encoded_dim), np.float32)
    off = 0
    for j in range(d):
        table = enc_tables[j]
        dim = table.shape[1]
        Z[:, off:off+dim] = table[X[:, j]]
        off += dim
    return Z, enc_tables

def train_mlp(Z, y, H, C, lr, epochs, batch, seed):
    n, k = Z.shape
    rng = np.random.default_rng(seed)
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params

def evaluate(Z, y, params, H, C):
    if H:
        W1, b1, W2, b2 = params
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        scores = h @ W2 + b2
    else:
        W1, b1 = params
        scores = Z @ W1 + b1
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    n_total = X.shape[0]
    n_val = n_total // 5
    train_idx = np.arange(n_total - n_val)
    val_idx = np.arange(n_total - n_val, n_total)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    best_acc = -1.0
    best_cfg = None
    best_enc_stats = None

    for H in H_OPTIONS:
        for lr in LR_OPTIONS:
            # Deterministic seed per config
            cfg_seed = int(hashlib.sha256(f"{H},{lr}".encode()).hexdigest()[:8], 16) % 1000000
            # Encode on training split
            Z_train, enc_tables = encode_features(X_train, types, fit=True)
            # Apply same encoding to validation
            Z_val, _ = encode_features(X_val, types, fit=False, stats=[(t.mean(), t.std() or 1.0) if types[j]=="ordinal" else np.unique(X_train[:,j]) for j,t in enumerate(enc_tables)])
            # Actually we need the stats from training split for each byte. Let's recompute properly.
            # We'll just re-encode validation using the same enc_tables (which are based on train stats).
            # The encode_features with fit=False expects stats in the same format as returned? Simpler: reuse enc_tables.
            Z_val = np.empty((X_val.shape[0], Z_train.shape[1]), np.float32)
            off = 0
            for j in range(X_val.shape[1]):
                table = enc_tables[j]
                dim = table.shape[1]
                Z_val[:, off:off+dim] = table[X_val[:, j]]
                off += dim

            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))
            params = train_mlp(Z_train, y_train, H, C, lr, epochs, BATCH, cfg_seed)
            acc = evaluate(Z_val, y_val, params, H, C)
            if acc > best_acc:
                best_acc = acc
                best_cfg = (H, lr)
                best_enc_stats = enc_tables  # tables are already the encoding tables (256 x dim)
    print(f"Tuned: H={best_cfg[0]}, lr={best_cfg[1]}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    H, lr = best_cfg
    Z_full, enc_tables = encode_features(X, types, fit=True)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_total))
    params = train_mlp(Z_full, y, H, C, lr, epochs, BATCH, SEED)

    # Build final lookup tables T[d][256][W] where W = H if H else C
    W = H if H else C
    d = X.shape[1]
    # First layer weights: params[0] shape (total_encoded_dim, W)
    W1 = params[0]
    b1 = params[1]
    T = []
    off = 0
    for j in range(d):
        table = enc_tables[j]  # (256, dim_j)
        dim_j = table.shape[1]
        # T_j = table @ W1[off:off+dim_j]  -> (256, W)
        T_j = table @ W1[off:off+dim_j]
        T.append(T_j.astype(np.float32))
        off += dim_j
    T = np.stack(T)  # (d, 256, W)

    # Pack weights
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        W2 = params[2]
        b2 = params[3]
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