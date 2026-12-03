```hypothesis
We propose label-embedding-linear: learn small embeddings (E=4) for categorical features and linear weights for ordinal features, then compress to per-feature 256×C lookup tables. This captures categorical interactions while keeping inference identical to label-linear (same cost). Hyperparameter E is chosen on the tuning split (last 20% of train.in). If dev accuracy ≤ 0.8524 (label-linear), the hypothesis fails.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (same as label-linear for Adam)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
E_CANDIDATES = [2, 4, 8, 16]  # embedding sizes to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_tuning(X, y):
    """Return (X_tr, y_tr, X_val, y_val) with last 20% as validation."""
    n = len(X)
    split = int(0.8 * n)
    return X[:split], y[:split], X[split:], y[split:]


def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)


def train_model(X_tr, y_tr, X_val, y_val, feature_types, E, rng):
    """Train embedding-linear model, return (T, b, val_acc)."""
    n_tr, d = X_tr.shape
    C = 2
    n_val = len(X_val)

    # Identify ordinal/categorical indices
    ord_idx = [j for j, t in enumerate(feature_types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(feature_types) if t == "categorical"]

    # Compute ordinal statistics on training split
    mu = {}
    sd = {}
    for j in ord_idx:
        v = X_tr[:, j].astype(np.float64)
        mu[j], sd[j] = v.mean(), v.std() or 1.0

    # Initialize parameters
    # Ordinal: weight vector per feature (C,)
    W_ord = {j: rng.normal(0, math.sqrt(6.0 / 1), size=C).astype(np.float32) for j in ord_idx}
    # Categorical: embedding (256, E) and projection (E, C)
    Emb = {j: rng.normal(0, math.sqrt(6.0 / E), size=(256, E)).astype(np.float32) for j in cat_idx}
    W_emb = {j: rng.normal(0, math.sqrt(6.0 / E), size=(E, C)).astype(np.float32) for j in cat_idx}
    # Bias (C,)
    b = np.zeros(C, dtype=np.float32)

    # Collect all parameters for Adam
    params = []
    param_names = []
    for j in ord_idx:
        params.append(W_ord[j]); param_names.append(f"W_ord_{j}")
    for j in cat_idx:
        params.append(Emb[j]); param_names.append(f"Emb_{j}")
        params.append(W_emb[j]); param_names.append(f"W_emb_{j}")
    params.append(b); param_names.append("b")

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            bs = len(yb)

            # Forward pass
            logits = np.tile(b, (bs, 1))
            # Ordinal contributions
            for j in ord_idx:
                z = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]
                logits += z[:, None] * W_ord[j]
            # Categorical contributions
            for j in cat_idx:
                emb = Emb[j][xb[:, j]]          # (bs, E)
                logits += emb @ W_emb[j]         # (bs, C)

            # Softmax cross-entropy gradient
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = probs / bs              # (bs, C)

            # Backward pass
            grads = []
            # Bias
            grads.append(np.sum(grad_logits, axis=0) + L2 * b)
            # Ordinal weights
            for j in ord_idx:
                z = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]
                grads.append(z[:, None].T @ grad_logits + L2 * W_ord[j])
            # Categorical embeddings and projections
            for j in cat_idx:
                emb = Emb[j][xb[:, j]]           # (bs, E)
                grads.append(emb.T @ grad_logits + L2 * W_emb[j])   # dW_emb
                # dEmb: accumulate per category
                dEmb = np.zeros_like(Emb[j])
                # For each sample, add grad_logits[i] @ W_emb[j].T to dEmb[xb[i, j]]
                # Vectorized with np.add.at
                grad_emb = grad_logits @ W_emb[j].T   # (bs, E)
                np.add.at(dEmb, xb[:, j], grad_emb)
                grads.append(dEmb + L2 * Emb[j])

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training, build lookup tables T (d, 256, C)
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        if j in ord_idx:
            for v in range(256):
                z = (v - mu[j]) / sd[j]
                T[j, v] = z * W_ord[j]
        else:
            T[j] = Emb[j] @ W_emb[j]   # (256, C)

    # Validation accuracy
    val_logits = np.tile(b, (n_val, 1))
    for j in ord_idx:
        z = (X_val[:, j].astype(np.float32) - mu[j]) / sd[j]
        val_logits += z[:, None] * W_ord[j]
    for j in cat_idx:
        val_logits += Emb[j][X_val[:, j]] @ W_emb[j]
    val_acc = accuracy(val_logits, y_val)

    return T, b, val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    feature_types = card["input"]["types"]
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Split for tuning
    X_tr, y_tr, X_val, y_val = split_tuning(X, y)

    # Choose best E on tuning split
    best_E, best_acc = None, -1.0
    for E in E_CANDIDATES:
        # Use a fresh RNG for each candidate to keep deterministic across runs
        cand_rng = np.random.default_rng(SEED + E)
        _, _, val_acc = train_model(X_tr, y_tr, X_val, y_val, feature_types, E, cand_rng)
        if val_acc > best_acc:
            best_acc, best_E = val_acc, E

    # Retrain on full data with best_E
    full_rng = np.random.default_rng(SEED + best_E)
    T, b, _ = train_model(X, y, X_val, y_val, feature_types, best_E, full_rng)

    # Write weights.bin (format: magic, d, H=0, C, then T (d*256*C floats), then b (C floats))
    magic = 0x54424C31
    H = 0
    W = C  # because H=0
    header = struct.pack("<4i", magic, d, H, C)
    body = T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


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