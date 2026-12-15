```hypothesis
Propose label-mlp-emb: learned embeddings for categorical features + one ReLU hidden layer.
Ordinal features are z-scored (fixed), categorical features get trained embeddings (size E).
A small grid search on the tuning split (last 20% of train) picks E and H, then we retrain on all data.
This should capture feature interactions better than label-linear while staying fast at inference.
If dev accuracy ≤ 0.8524 (label-linear) the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# hyper-parameter grid searched on the tuning split (last 20% of train.in)
EMBED_SIZES = [4, 8]
HIDDEN_SIZES = [32, 64, 128]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """Return gradient of softmax cross-entropy w.r.t. logits."""
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def train_model(X, y, cat_idx, ord_idx, E, H, rng, n_epochs):
    """Train embeddings + 1-hidden-layer MLP on (X, y). Return params."""
    n, d = X.shape
    C = 2
    # Build encoding matrices for ordinal features (fixed, not trained)
    ord_enc = {}
    for j in ord_idx:
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        ord_enc[j] = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]   # (256,1)

    # Trainable embeddings for categorical features
    cat_emb = {}
    for j in cat_idx:
        cat_emb[j] = rng.uniform(-0.1, 0.1, (256, E)).astype(np.float32)

    # MLP weights
    D = len(ord_idx) * 1 + len(cat_idx) * E
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    # Adam state
    params = [W1, b1, W2, b2] + [cat_emb[j] for j in cat_idx]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # Forward: build concatenated input matrix
            Z = np.empty((bs, D), np.float32)
            off = 0
            for j in range(d):
                if j in ord_enc:
                    Z[:, off] = ord_enc[j][xb[:, j], 0]
                    off += 1
                else:
                    Z[:, off:off+E] = cat_emb[j][xb[:, j]]
                    off += E

            h_pre = Z @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2

            # Loss gradient
            g = softmax_cross_entropy_grad(logits, yb)

            # Back-prop
            dW2 = h.T @ g + L2 * W2
            db2 = g.sum(0)
            dh = (g @ W2.T) * (h_pre > 0)
            dW1 = Z.T @ dh + L2 * W1
            db1 = dh.sum(0)
            dZ = dh @ W1.T

            # Gradients for embeddings
            grads = [dW1, db1, dW2, db2]
            off = 0
            for j in range(d):
                if j in ord_enc:
                    off += 1
                else:
                    g_emb = np.zeros_like(cat_emb[j])
                    np.add.at(g_emb, xb[:, j], dZ[:, off:off+E])
                    g_emb += L2 * cat_emb[j]
                    grads.append(g_emb)
                    off += E

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return ord_enc, cat_emb, W1, b1, W2, b2


def evaluate(X, y, cat_idx, ord_idx, ord_enc, cat_emb, W1, b1, W2, b2):
    n, d = X.shape
    E = next(iter(cat_emb.values())).shape[1]
    D = len(ord_idx) + len(cat_idx) * E
    Z = np.empty((n, D), np.float32)
    off = 0
    for j in range(d):
        if j in ord_enc:
            Z[:, off] = ord_enc[j][X[:, j], 0]
            off += 1
        else:
            Z[:, off:off+E] = cat_emb[j][X[:, j]]
            off += E
    h = np.maximum(Z @ W1 + b1, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    types = card["input"]["types"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]

    # Split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_params = -1, None, None
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))

    for E in EMBED_SIZES:
        for H in HIDDEN_SIZES:
            rng_split = np.random.default_rng(SEED)  # deterministic per config
            params = train_model(X_tr, y_tr, cat_idx, ord_idx, E, H, rng_split, n_epochs)
            acc = evaluate(X_tune, y_tune, cat_idx, ord_idx, *params)
            if acc > best_acc:
                best_acc, best_cfg = acc, (E, H)
                best_params = params

    # Retrain on full data with best config
    E, H = best_cfg
    rng_full = np.random.default_rng(SEED)
    n_epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    ord_enc, cat_emb, W1, b1, W2, b2 = train_model(X, y, cat_idx, ord_idx, E, H, rng_full, n_epochs_full)

    # Build per-feature lookup tables T[j][256][H] = encoding_j @ W1_slice
    D = len(ord_idx) + len(cat_idx) * E
    T = np.zeros((d, 256, H), np.float32)
    off = 0
    for j in range(d):
        if j in ord_enc:
            T[j] = ord_enc[j] @ W1[off:off+1]          # (256,1) @ (1,H) -> (256,H)
            off += 1
        else:
            T[j] = cat_emb[j] @ W1[off:off+E]          # (256,E) @ (E,H) -> (256,H)
            off += E

    # Write weights.bin
    # Magic 0x454D4C50 ('PML E' little-endian), d, H, C
    C = card["classes"]
    magic = 0x454D4C50
    header = struct.pack("<4i", magic, d, H, C)
    out = header + T.astype("<f4").tobytes() + b1.astype("<f4").tobytes() + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x454D4C50) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(acc, b1, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            for (int c = 0; c < C; c++) sc[c] += ah * W2[(long)h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```