```hypothesis
We propose label-poly2: a polynomial logistic regression that expands the 64 ordinal pixel features with all pairwise products (degree‑2 polynomial features, 2144 dimensions) and trains a linear classifier with Adam + L2. Pixel interactions are crucial for digit shapes; this adds only ~85 kB weights and ~21k multiply‑adds per inference. If dev accuracy does not exceed label‑linear’s 0.9613, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning on last 20% of train.in
L2_GRID = [1e-3, 1e-4, 1e-5]
LR_GRID   = [1e-3, 3e-3, 1e-2]
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def expand(X):
    """X: (n,64) float32 -> (n,2144) float32 with linear + all pairwise products."""
    n = X.shape[0]
    Z = np.empty((n, 2144), dtype=np.float32)
    Z[:, :64] = X
    col = 64
    for i in range(64):
        xi = X[:, i]
        for j in range(i, 64):
            Z[:, col] = xi * X[:, j]
            col += 1
    return Z

def train_model(Z, y, C, lr, l2, epochs, batch, rng):
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + l2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]          # 64
    n = X.shape[0]

    # Split: last 20% for tuning (file order)
    split = int(n * 0.8)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    # Compute z‑score statistics on training portion only
    mu = X_train.mean(axis=0).astype(np.float64)
    sd = X_train.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    X_train_z = ((X_train - mu) / sd).astype(np.float32)
    X_tune_z  = ((X_tune  - mu) / sd).astype(np.float32)

    Z_train = expand(X_train_z)
    Z_tune  = expand(X_tune_z)

    rng = np.random.default_rng(SEED)
    best_acc, best_lr, best_l2 = -1, LR_GRID[0], L2_GRID[0]
    tune_epochs = min(20, math.ceil(SAMPLES / len(y_train)))

    for l2 in L2_GRID:
        for lr in LR_GRID:
            W, b = train_model(Z_train, y_train, C, lr, l2, tune_epochs, BATCH, rng)
            # evaluate on tune
            S = Z_tune @ W + b
            pred = S.argmax(axis=1)
            acc = (pred == y_tune).mean()
            if acc > best_acc:
                best_acc, best_lr, best_l2 = acc, lr, l2

    # Retrain on full data with best hyperparameters
    mu_full = X.mean(axis=0).astype(np.float64)
    sd_full = X.std(axis=0).astype(np.float64)
    sd_full[sd_full == 0] = 1.0
    X_full_z = ((X - mu_full) / sd_full).astype(np.float32)
    Z_full = expand(X_full_z)

    full_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    rng = np.random.default_rng(SEED)
    W, b = train_model(Z_full, y, C, best_lr, best_l2, full_epochs, BATCH, rng)

    # Write weights: magic, d, C, mean[64], std[64], W[2144,10], b[10] (all float32 LE)
    magic = 0x504F4C59  # "POLY"
    out = struct.pack("<3i", magic, d, C)
    out += mu_full.astype("<f4").tobytes()
    out += sd_full.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x504F4C59) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 64 || C != 10) { fprintf(stderr, "unexpected d/C\n"); return 3; }
    const int P = 2144;  // 64 + 64*65/2
    long expected = 12 + (long)d * 4 * 2 + (long)P * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (long)P * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64], phi[2144], scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];
        // linear terms
        for (int j = 0; j < d; j++) phi[j] = z[j];
        int idx = d;
        for (int u = 0; u < d; u++) {
            for (int v = u; v < d; v++) {
                phi[idx++] = z[u] * z[v];
            }
        }
        // scores = phi @ W + b
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int p = 0; p < P; p++) {
            float fp = phi[p];
            const float *wp = W + (long)p * C;
            for (int c = 0; c < C; c++) scores[c] += fp * wp[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```