```hypothesis
Family: label-mlp2h (two-hidden-layer MLP with per-byte lookup tables).
Why: Optdigits has 64 ordinal pixel features (0-16) and 10 classes. A linear model (label-linear) gets 96.1%; a one-hidden-layer MLP (label-mlp16) gets 97.7%. Adding a second hidden layer should capture more complex feature interactions while staying tiny (≈4 MB weights, ≈20k FLOPs/item). We'll tune H1,H2,lr,L2 on the last 20% of train.in, then retrain on all data.
Failure signal: If dev accuracy ≤ 0.965 or inference cost exceeds label-mlp16 by >2×, the extra depth isn't justified.
```

```python
"""label-mlp2h: two-hidden-layer MLP with per-byte lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Tunes H1,H2,lr,L2 on last 20% of train.in (file order), then retrains on all data.
Weights format: magic 0x4D4C5032, d, H1, H2, C; float32 T[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
SAMPLES = 600000
MAX_EPOCHS = 100
BATCH = 64

# Hyperparameter grid for validation split
H1_CHOICES = [32, 64]
H2_CHOICES = [16, 32]
LR_CHOICES = [1e-3, 3e-3]
L2_CHOICES = [1e-4, 1e-3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_features(X, types, fit=True, stats=None):
    """Return (Z, encoders, stats). Z is float32 (n, k)."""
    n, d = X.shape
    encoders = []
    off = 0
    if fit:
        stats = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            if fit:
                mu, sd = v.mean(), v.std() or 1.0
                stats.append((mu, sd))
            else:
                mu, sd = stats[j]
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)  # (256,1)
            encoders.append(E)
            off += 1
        else:
            if fit:
                vals = np.unique(X[:, j])
                stats.append(vals)
            else:
                vals = stats[j]
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            encoders.append(E)
            off += len(vals)
    Z = np.empty((n, off), np.float32)
    col = 0
    for j, E in enumerate(encoders):
        w = E.shape[1]
        Z[:, col:col + w] = E[X[:, j]]
        col += w
    return Z, encoders, stats


def softmax_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits (n, C)."""
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n


def train_mlp(Z_tr, y_tr, Z_val, y_val, H1, H2, lr, l2, epochs, rng):
    n, k = Z_tr.shape
    C = 10
    # Xavier init
    W1 = (rng.uniform(-1, 1, (k, H1)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val = -1.0
    best_params = None
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            # forward
            a1 = z @ W1 + b1
            h1 = np.maximum(a1, 0)
            a2 = h1 @ W2 + b2
            h2 = np.maximum(a2, 0)
            logits = h2 @ W3 + b3
            # backward
            g3 = softmax_grad(logits, yy)
            g2 = (g3 @ W3.T) * (a2 > 0)
            g1 = (g2 @ W2.T) * (a1 > 0)
            grads = [
                z.T @ g1 + l2 * W1, g1.sum(0),
                h1.T @ g2 + l2 * W2, g2.sum(0),
                h2.T @ g3 + l2 * W3, g3.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation accuracy
        a1 = Z_val @ W1 + b1
        h1 = np.maximum(a1, 0)
        a2 = h1 @ W2 + b2
        h2 = np.maximum(a2, 0)
        logits = h2 @ W3 + b3
        pred = logits.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_val, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    n = X.shape[0]
    val_start = int(0.8 * n)
    idx_tr = np.arange(val_start)
    idx_val = np.arange(val_start, n)
    X_tr, y_tr = X[idx_tr], y[idx_tr]
    X_val, y_val = X[idx_val], y[idx_val]

    # Encode training split, get stats
    Z_tr, encoders, stats = encode_features(X_tr, types, fit=True)
    # Encode validation split using same stats
    Z_val, _, _ = encode_features(X_val, types, fit=False, stats=stats)

    rng = np.random.default_rng(SEED)
    best_config = None
    best_val_acc = -1.0
    best_params = None

    # Grid search
    for H1 in H1_CHOICES:
        for H2 in H2_CHOICES:
            for lr in LR_CHOICES:
                for l2 in L2_CHOICES:
                    # Derive a seed for this config
                    config_seed = (H1 * 1000 + H2) * 10000 + int(lr * 1e6) * 100 + int(l2 * 1e6)
                    cfg_rng = np.random.default_rng(config_seed)
                    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
                    val_acc, params = train_mlp(Z_tr, y_tr, Z_val, y_val, H1, H2, lr, l2, epochs, cfg_rng)
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_config = (H1, H2, lr, l2)
                        best_params = params
    H1, H2, lr, l2 = best_config
    print(f"Best config: H1={H1}, H2={H2}, lr={lr}, L2={l2}, val_acc={best_val_acc:.4f}", file=sys.stderr)

    # Retrain on all data
    Z_all, encoders, stats = encode_features(X, types, fit=True)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng_all = np.random.default_rng(SEED + 12345)  # fixed seed for final training
    _, final_params = train_mlp(Z_all, y, Z_all, y, H1, H2, lr, l2, epochs, rng_all)
    W1, b1, W2, b2, W3, b3 = final_params

    # Build per-byte lookup tables T[d][256][H1]
    T = np.empty((d, 256, H1), np.float32)
    off = 0
    for j, E in enumerate(encoders):
        w = E.shape[1]
        T[j] = (E @ W1[off:off + w]).astype(np.float32)
        off += w

    # Pack weights
    magic = 0x4D4C5032  # 'MLP2'
    hdr = struct.pack("<5i", magic, d, H1, H2, C)
    out = hdr
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-mlp2h inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class 0-9).
 * Weights format: int32 magic(0x4D4C5032), d, H1, H2, C;
 * float32 T[d][256][H1], b1[H1], W2[H1][H2], b2[H2], W3[H2][C], b3[C]. */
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 20L
        + 4L * d * 256 * H1
        + 4L * H1
        + 4L * H1 * H2
        + 4L * H2
        + 4L * H2 * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // First layer: acc = b1 + sum_j T[j][xi[j]]
        memcpy(h1, b1, sizeof(float) * H1);
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += t[u];
        }
        // ReLU
        for (int u = 0; u < H1; u++) if (h1[u] < 0.0f) h1[u] = 0.0f;

        // Second layer: h2 = ReLU(h1 @ W2 + b2)
        memcpy(h2, b2, sizeof(float) * H2);
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) h2[v] += hu * w[v];
        }
        for (int v = 0; v < H2; v++) if (h2[v] < 0.0f) h2[v] = 0.0f;

        // Output layer: sc = h2 @ W3 + b3
        memcpy(sc, b3, sizeof(float) * C);
        for (int v = 0; v < H2; v++) {
            float hv = h2[v];
            if (hv == 0.0f) continue;
            const float *w = W3 + (long)v * C;
            for (int c = 0; c < C; c++) sc[c] += hv * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```