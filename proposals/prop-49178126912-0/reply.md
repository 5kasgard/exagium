```hypothesis
Family: label-catlinear. Treat all 64 ordinal pixel features as categorical (one-hot) instead of z-scored linear, giving a full 256×10 lookup table per pixel. This captures non-monotonic pixel–class relationships while keeping the exact same inference cost as label-linear (same table lookup). Tuning L2 and learning rate on the last 20% of train.in should yield higher dev accuracy than label-linear's 0.9613. Failure: dev accuracy ≤ 0.9613.
```

```python
"""label-catlinear: linear model on one-hot encoded byte features (categorical treatment).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes each byte as one-hot over values seen in training data (unseen -> zero row).
Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000 / n)).
Exported as per-byte lookup tables: int32 magic 0x54424C31, d, H=0, C; float32 T[d][256][C], b1[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoding(X, d):
    """Return list of encoding matrices E_j (256 x k_j) for each feature."""
    enc = []
    for j in range(d):
        vals = np.unique(X[:, j])
        k = len(vals)
        E = np.zeros((256, k), dtype=np.float32)
        E[vals, np.arange(k)] = 1.0
        enc.append(E)
    return enc


def encode_data(X, enc):
    """X: (n, d) uint8 -> Z: (n, sum k_j) float32"""
    parts = [E[X[:, j]] for j, E in enumerate(enc)]
    return np.concatenate(parts, axis=1).astype(np.float32)


def train_model(Z, y, C, lr, l2, batch, max_epochs, rng):
    n, k = Z.shape
    W1 = np.zeros((k, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W1 + b1
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + l2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W1, b1


def evaluate(Z, y, W1, b1):
    S = Z @ W1 + b1
    pred = S.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # hyperparameter grid
    lr_grid = [3e-3, 1e-3, 1e-2]
    l2_grid = [1e-4, 1e-3, 1e-5]
    best_acc = -1.0
    best_lr, best_l2 = LR, L2

    for lr in lr_grid:
        for l2 in l2_grid:
            rng = np.random.default_rng(SEED)
            enc = build_encoding(X_tr, d)
            Z_tr = encode_data(X_tr, enc)
            Z_val = encode_data(X_val, enc)
            max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
            W1, b1 = train_model(Z_tr, y_tr, C, lr, l2, BATCH, max_epochs, rng)
            acc = evaluate(Z_val, y_val, W1, b1)
            if acc > best_acc:
                best_acc = acc
                best_lr, best_l2 = lr, l2

    # final training on all data
    rng = np.random.default_rng(SEED)
    enc = build_encoding(X, d)
    Z = encode_data(X, enc)
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W1, b1 = train_model(Z, y, C, best_lr, best_l2, BATCH, max_epochs, rng)

    # build per-byte lookup tables T[j][v] = enc_j[v] @ W1 -> (256, C)
    T_list = []
    off = 0
    for E in enc:
        k = E.shape[1]
        T_list.append((E @ W1[off:off + k]).astype(np.float32))
        off += k
    T = np.stack(T_list)  # (d, 256, C)

    # pack weights.bin
    out = struct.pack("<4i", 0x54424C31, d, 0, C)  # H=0
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-catlinear: linear model on one-hot encoded byte features.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format: int32 magic 0x54424C31, d, H=0, C; float32 T[d][256][C], b1[C]. */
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