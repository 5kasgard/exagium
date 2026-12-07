```hypothesis
We propose label-linear-onehot: a linear model with one-hot encoding per pixel (0-16) instead of ordinal z-scoring. Optdigits pixel intensities may have non-linear class relationships; one-hot captures this without increasing inference cost (same lookup table size). L2 regularization strength is tuned on the 20% holdout split. If dev accuracy does not exceed label-linear's 0.9613, the non-linearity assumption is invalid or overfitting dominates.
```

```python
"""Linear model with one-hot encoding per pixel (label-linear-onehot).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes each of the 64 pixels as 17 one-hot categories (0..16), learns a linear
logistic regression with Adam (lr=3e-3). L2 chosen from grid on last 20% of train.
Exports same table format as label-linear: magic 0x54424C31, d, H=0, C; float32
T[d][256][C], b1[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
TUNE_EPOCHS = 30
L2_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # One-hot encoding for each pixel (0..16)
    enc = []
    for j in range(d):
        E = np.zeros((256, 17), dtype=np.float32)
        E[np.arange(17), np.arange(17)] = 1.0
        enc.append(E)

    # Build design matrix Z (n, d*17)
    Z = np.concatenate([enc[j][X[:, j]] for j in range(d)], axis=1).astype(np.float32)

    # Split: last 20% for tuning
    tune_size = n // 5
    train_size = n - tune_size
    Z_train, Z_tune = Z[:train_size], Z[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)

    def train_model(Z_tr, y_tr, Z_val, y_val, L2, epochs, init_seed):
        """Train linear model, return (W1, b1, val_acc)."""
        k = Z_tr.shape[1]
        rng_init = np.random.default_rng(init_seed)
        W1 = (rng_init.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        n_tr = Z_tr.shape[0]
        for _ in range(epochs):
            order = rng.permutation(n_tr)
            for s in range(0, n_tr, BATCH):
                idx = order[s:s + BATCH]
                z, yy = Z_tr[idx], y_tr[idx]
                S = z @ W1 + b1
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                g = (P / len(yy)).astype(np.float32)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        if Z_val is not None:
            S_val = Z_val @ W1 + b1
            pred = np.argmax(S_val, axis=1)
            acc = (pred == y_val).mean()
        else:
            acc = 0.0
        return W1, b1, acc

    # Grid search on tuning split
    best_L2 = L2_GRID[0]
    best_acc = -1.0
    for i, L2 in enumerate(L2_GRID):
        _, _, acc = train_model(Z_train, y_train, Z_tune, y_tune, L2, TUNE_EPOCHS, SEED + i + 1)
        if acc > best_acc:
            best_acc = acc
            best_L2 = L2

    # Retrain on full data
    W1, b1, _ = train_model(Z, y, None, None, best_L2, MAX_EPOCHS, SEED)

    # Export weights in table format (H=0, W=C)
    T_list = []
    off = 0
    for j in range(d):
        seg = W1[off:off + 17]          # (17, C)
        Tj = enc[j] @ seg               # (256, C)
        T_list.append(Tj.astype(np.float32))
        off += 17
    T = np.stack(T_list)                # (d, 256, C)

    magic = 0x54424C31
    H = 0
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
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