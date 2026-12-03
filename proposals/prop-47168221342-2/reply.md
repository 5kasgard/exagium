```hypothesis
Family: label-elm (Extreme Learning Machine). Random fixed hidden layer with ReLU, output weights solved by ridge regression. Captures non-linear interactions without backprop, so training is deterministic and fast (one linear solve). Expect dev accuracy > label-linear (0.8524) with inference cost only modestly higher (small H). If accuracy ≤ 0.8524 or Ir/item > 2000, the hypothesis fails.
```

```python
"""label-elm: Extreme Learning Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: ordinal -> z-scored, categorical -> one-hot over training values.
Hidden layer: H ReLU units with random weights (Xavier uniform). Output: ridge regression (L2=1e-4).
H chosen on last 20% of train.in (tuning split) from {16,32,64,128}, then retrained on all train.
Weights format: magic=0x454C4D31, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED_BASE = 1
L2 = 1e-4
H_CANDIDATES = (16, 32, 64, 128)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def expand(card, X):
    """Return expanded matrix Z (n, D), list of per-feature encoding matrices E_j (256, E_j), and D."""
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])          # (256,1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)                                              # (256, n_cat)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    return Z, enc


def ridge_fit(H, Y, l2):
    """Solve (H^T H + l2 I) W = H^T Y for W (H x C). H: (n, H), Y: (n, C) one-hot."""
    n, h = H.shape
    c = Y.shape[1]
    A = H.T @ H + l2 * np.eye(h, dtype=np.float64)
    B = H.T @ Y.astype(np.float64)
    W = np.linalg.solve(A, B).astype(np.float32)   # (H, C)
    b = Y.mean(axis=0).astype(np.float32) - (H.mean(axis=0) @ W)  # (C,)
    return W, b


def accuracy(H, Y, W, b):
    S = H @ W + b
    pred = S.argmax(axis=1)
    true = Y.argmax(axis=1)
    return (pred == true).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_raw = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # Expand features
    Z, enc = expand(card, X)
    D = Z.shape[1]

    # One-hot labels
    Y = np.zeros((n, C), np.float32)
    Y[np.arange(n), y_raw] = 1.0

    # Tuning split: last 20%
    split = n - n // 5
    Z_tr, Z_te = Z[:split], Z[split:]
    Y_tr, Y_te = Y[:split], Y[split:]

    best_H, best_acc = H_CANDIDATES[0], -1.0
    for H in H_CANDIDATES:
        rng = np.random.default_rng(SEED_BASE + H)
        # Xavier uniform for W1
        W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        # Hidden activations
        H_tr = np.maximum(Z_tr @ W1 + b1, 0, dtype=np.float32)
        H_te = np.maximum(Z_te @ W1 + b1, 0, dtype=np.float32)
        # Ridge regression on output
        W2, b2 = ridge_fit(H_tr, Y_tr, L2)
        acc = accuracy(H_te, Y_te, W2, b2)
        if acc > best_acc:
            best_acc, best_H = acc, H

    # Retrain on all data with best_H
    rng = np.random.default_rng(SEED_BASE + best_H)
    W1 = (rng.uniform(-1, 1, (D, best_H)) * math.sqrt(6.0 / D)).astype(np.float32)
    b1 = np.zeros(best_H, np.float32)
    H_all = np.maximum(Z @ W1 + b1, 0, dtype=np.float32)
    W2, b2 = ridge_fit(H_all, Y, L2)

    # Build lookup tables T[j][v] = contribution to hidden pre-activation (length H)
    off = 0
    T = []
    for j, E in enumerate(enc):
        ej = E.shape[1]
        # T_j = E (256, ej) @ W1[off:off+ej] (ej, H) -> (256, H)
        T_j = (E.astype(np.float32) @ W1[off:off+ej]).astype(np.float32)
        T.append(T_j)
        off += ej
    T = np.stack(T)  # (d, 256, H)

    # Write weights
    d = card["input"]["bytes"]
    H = best_H
    magic = 0x454C4D31  # "ELM1"
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-elm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: one byte class index.
 * Weights format: magic=0x454C4D31, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x454C4D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || H < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hid = malloc(sizeof(float) * H);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int h = 0; h < H; h++) hid[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *tj = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) hid[h] += tj[h];
        }
        for (int h = 0; h < H; h++) if (hid[h] < 0.0f) hid[h] = 0.0f;

        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hid[h];
            if (hv == 0.0f) continue;
            const float *w2h = W2 + (long)h * C;
            for (int c = 0; c < C; c++) sc[c] += hv * w2h[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```