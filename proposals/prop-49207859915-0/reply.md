```hypothesis
The optdigits task has 64 ordinal pixel features (0..16) with local spatial structure. A linear model (label-linear) ignores feature interactions, achieving 96.13% accuracy. A small MLP with one hidden layer can capture pairwise interactions and non-linearities. label-mlp16 (H=16) reaches 97.70%. We propose label-mlp32: a one-hidden-layer MLP with H=32, tuned on the last 20% of training data, to increase capacity while keeping inference cost low (~64*32 + 32*10 = 2368 multiply-adds per item). If dev accuracy does not exceed 97.70% or cost exceeds label-mlp16 significantly, the hypothesis fails.
```

```python
"""label-mlp32: one-hidden-layer MLP with per-pixel lookup tables, H chosen on tuning split.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (can be tuned on the tuning split)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H_CANDIDATES = [16, 32, 64]  # hidden sizes to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_ordinal(X, means, stds):
    """X: (n, d) uint8 -> (n, d) float32 z-scored using precomputed means/stds."""
    return ((X.astype(np.float32) - means) / stds).astype(np.float32)


def make_lookup_tables(means, stds, W1, d, W):
    """Build T[j][v] = (v - mean_j)/std_j * W1[j] for v in 0..255."""
    T = np.zeros((d, 256, W), dtype=np.float32)
    for j in range(d):
        scaled = (np.arange(256, dtype=np.float32) - means[j]) / stds[j]
        T[j] = scaled[:, None] * W1[j]  # (256, W)
    return T


def train_model(X_tr, y_tr, X_val, y_val, H, rng):
    """Train on (X_tr, y_tr), validate on (X_val, y_val). Return (params, means, stds, val_acc)."""
    n, d = X_tr.shape
    C = 10
    W = H

    # Compute ordinal scaling on training split
    means = X_tr.mean(axis=0).astype(np.float32)
    stds = X_tr.std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0

    Z_tr = encode_ordinal(X_tr, means, stds)  # (n, d)
    Z_val = encode_ordinal(X_val, means, stds)

    # Initialize weights
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Validation accuracy
    a_val = Z_val @ W1 + b1
    h_val = np.maximum(a_val, 0)
    logits_val = h_val @ W2 + b2
    preds = logits_val.argmax(axis=1)
    val_acc = (preds == y_val).mean()
    return params, means, stds, val_acc


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]

    # Split: last 20% for tuning (file order)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    best_H = H_CANDIDATES[0]
    best_acc = -1.0
    best_params = None
    best_means = None
    best_stds = None

    for H in H_CANDIDATES:
        # Use a different seed for each candidate to avoid correlation, but deterministic
        cand_rng = np.random.default_rng(SEED + H)
        params, means, stds, val_acc = train_model(X_tr, y_tr, X_val, y_val, H, cand_rng)
        if val_acc > best_acc:
            best_acc = val_acc
            best_H = H
            best_params = params
            best_means = means
            best_stds = stds

    # Retrain on full data with best_H
    full_rng = np.random.default_rng(SEED + best_H + 1000)
    W1, b1, W2, b2 = best_params  # we will retrain, so reinitialize
    # Actually retrain from scratch on full data
    params_full, means_full, stds_full, _ = train_model(X, y, X[:1], y[:1], best_H, full_rng)
    W1, b1, W2, b2 = params_full

    # Build lookup tables T for inference
    W = best_H
    T = make_lookup_tables(means_full, stds_full, W1, d, W)

    # Pack weights: magic, d, H, C; then T (d*256*W floats), b1 (W), W2 (H*C), b2 (C)
    magic = 0x54424C31  # 'TBL1'
    out = struct.pack("<4i", magic, d, best_H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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