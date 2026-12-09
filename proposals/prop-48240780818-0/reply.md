```hypothesis
Family: label-mlp8 (one-hidden-layer MLP with 8 ReLU units, per-byte z-score tables).
Why: The 8x8 optdigits pixels are ordinal counts 0..16; a tiny non-linear layer can capture pixel interactions that a linear model misses. With H=8 the inference cost (lookup table 64×256×8 + 8×10) should be ~40% lower than label-mlp16 (H=16) while still beating label-linear (0.9613). If dev accuracy ≤0.9613 or instructions/item ≥5059, the hypothesis fails.
```

```python
"""label-mlp8: one-hidden-layer MLP (H=8) with per-byte z-score lookup tables.
Hyperparameters (H, lr, L2, epochs) are chosen on the last 20% of train.in (file order),
then the model is retrained on the full training set. Deterministic (seed=1), single-thread."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split
GRID = [
    {"H": 4, "lr": 3e-3, "L2": 1e-4, "batch": 64, "max_epochs": 100},
    {"H": 8, "lr": 3e-3, "L2": 1e-4, "batch": 64, "max_epochs": 100},
    {"H": 12, "lr": 3e-3, "L2": 1e-4, "batch": 64, "max_epochs": 100},
    {"H": 16, "lr": 3e-3, "L2": 1e-4, "batch": 64, "max_epochs": 100},
    {"H": 8, "lr": 1e-3, "L2": 1e-4, "batch": 64, "max_epochs": 100},
    {"H": 8, "lr": 1e-2, "L2": 1e-4, "batch": 64, "max_epochs": 100},
    {"H": 8, "lr": 3e-3, "L2": 1e-3, "batch": 64, "max_epochs": 100},
]

SEED = 1
SAMPLES = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode(X, means, stds):
    """X: (n, d) uint8 -> (n, d) float32 z-scored per byte."""
    n, d = X.shape
    Z = np.empty((n, d), dtype=np.float32)
    for j in range(d):
        Z[:, j] = (X[:, j].astype(np.float32) - means[j]) / stds[j]
    return Z


def train_model(Z, y, C, H, lr, L2, batch, max_epochs, rng):
    n, k = Z.shape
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
    epochs = min(max_epochs, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [
                    z.T @ gh + L2 * W1,
                    gh.sum(0),
                    h.T @ g + L2 * W2,
                    g.sum(0),
                ]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def accuracy(Z, y, params, C):
    if len(params) == 4:
        W1, b1, W2, b2 = params
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        W1, b1 = params
        logits = Z @ W1 + b1
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def build_tables(enc_means, enc_stds, W1, b1, H, C):
    """Construct T[d][256][W] and biases for the table format."""
    d = len(enc_means)
    W = H if H else C
    T = np.zeros((d, 256, W), dtype=np.float32)
    for j in range(d):
        vals = (np.arange(256, dtype=np.float32) - enc_means[j]) / enc_stds[j]
        T[j, :, :] = vals[:, None] @ W1[j:j+1, :]  # (256,1) @ (1,W) -> (256,W)
    return T


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # Split: last 20% for tuning (file order)
    split = int(0.8 * n)
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]

    # Compute per-byte mean/std on training split
    means = X_tr.mean(axis=0).astype(np.float32)
    stds = X_tr.std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0

    Z_tr = encode(X_tr, means, stds)
    Z_tune = encode(X_tune, means, stds)

    # Grid search
    best_acc = -1.0
    best_hp = None
    best_params = None
    for hp in GRID:
        rng = np.random.default_rng(SEED)
        params = train_model(Z_tr, y_tr, C, **hp, rng=rng)
        acc = accuracy(Z_tune, y_tune, params, C)
        if acc > best_acc:
            best_acc = acc
            best_hp = hp
            best_params = params

    # Retrain on full data with best hyperparameters
    means_full = X.mean(axis=0).astype(np.float32)
    stds_full = X.std(axis=0).astype(np.float32)
    stds_full[stds_full == 0] = 1.0
    Z_full = encode(X, means_full, stds_full)
    rng = np.random.default_rng(SEED)
    final_params = train_model(Z_full, y, C, **best_hp, rng=rng)

    # Build lookup tables for inference
    H = best_hp["H"]
    W = H if H else C
    if H:
        W1, b1, W2, b2 = final_params
    else:
        W1, b1 = final_params
        W2 = b2 = None

    T = build_tables(means_full, stds_full, W1, b1, H, C)

    # Write weights.bin (table family format)
    magic = 0x54424C31
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class index 0..9).
 * Weights format: magic 0x54424C31, int32 d, H, C; float32 T[d][256][W], b1[W];
 * if H>0: float32 W2[H][C], b2[C] (W = H, else W = C). */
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