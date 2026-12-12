```hypothesis
We propose "label-elm", an Extreme Learning Machine: a single hidden layer with fixed random weights (deterministic seed) and a ridge-regressed output layer. The first layer uses per-pixel z-scored lookup tables for fast inference. This gives non-linear modeling with O(1) training (one linear solve) and very low inference cost. It should beat the linear baseline on this non-linear vision task. If dev accuracy does not exceed label-linear (0.9613), random projections are insufficient for this dataset.
```

```python
"""label-elm: Extreme Learning Machine for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single thread. Hidden size H=128.
Per-pixel z-score encoding, random hidden weights, ridge regression on ReLU activations.
Hyperparameter lambda chosen on last 20% of train.in (tuning split), then retrain on all.
Weights format: magic 0x454C4D31, int32 d,H,C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 128
SEED = 12345
LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def solve_ridge(H_mat, Y, lam):
    """H_mat: (n, H+1) with bias column, Y: (n, C) one-hot. Returns (H+1, C) weights."""
    # (H^T H + lam I) W = H^T Y
    HTH = H_mat.T @ H_mat
    HTH[np.diag_indices_from(HTH)] += lam
    HTY = H_mat.T @ Y
    # Use float64 for stability
    W = np.linalg.solve(HTH.astype(np.float64), HTY.astype(np.float64))
    return W.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]

    # Tuning split: last 20%
    split = int(0.8 * n)
    idx_tr, idx_va = np.arange(split), np.arange(split, n)
    X_tr, y_tr = X[idx_tr], y[idx_tr]
    X_va, y_va = X[idx_va], y[idx_va]

    # One-hot labels
    Y_tr = np.zeros((len(y_tr), C), np.float32)
    Y_tr[np.arange(len(y_tr)), y_tr] = 1.0
    Y_va = np.zeros((len(y_va), C), np.float32)
    Y_va[np.arange(len(y_va)), y_va] = 1.0

    rng = np.random.default_rng(SEED)
    # Fixed random hidden weights (same for all lambdas)
    W1_rand = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1_rand = np.zeros(H, np.float32)

    best_lam, best_acc = None, -1.0
    for lam in LAMBDA_GRID:
        # Compute encoding on training subset
        mu = X_tr.mean(axis=0).astype(np.float64)
        sd = X_tr.std(axis=0).astype(np.float64)
        sd[sd == 0] = 1.0

        # Precompute lookup tables for this subset (but we only need hidden activations)
        # We'll compute hidden activations directly for train and validation
        def compute_hidden(X_sub):
            # Z = (X_sub - mu) / sd  -> (n_sub, d)
            Z = (X_sub.astype(np.float64) - mu) / sd
            # Hidden pre-activation: Z @ W1_rand + b1_rand
            A = Z @ W1_rand + b1_rand
            # ReLU
            H_act = np.maximum(A, 0, dtype=np.float32)
            # Add bias column
            return np.hstack([H_act, np.ones((H_act.shape[0], 1), np.float32)])

        H_tr = compute_hidden(X_tr)
        H_va = compute_hidden(X_va)

        # Solve ridge regression
        W_full = solve_ridge(H_tr, Y_tr, lam)  # (H+1, C)
        W2 = W_full[:H]  # (H, C)
        b2 = W_full[H]   # (C,)

        # Validation accuracy
        scores_va = H_va[:, :H] @ W2 + b2
        pred_va = scores_va.argmax(axis=1)
        acc = (pred_va == y_va).mean()
        if acc > best_acc:
            best_acc, best_lam = acc, lam

    # Retrain on full data with best lambda
    mu_full = X.mean(axis=0).astype(np.float64)
    sd_full = X.std(axis=0).astype(np.float64)
    sd_full[sd_full == 0] = 1.0

    # Build lookup tables T[d][256][H] for final model
    T = np.zeros((d, 256, H), np.float32)
    for j in range(d):
        scale = 1.0 / sd_full[j]
        offset = -mu_full[j] * scale
        for v in range(256):
            T[j, v] = (v * scale + offset) * W1_rand[j]

    # Compute hidden activations for full training set
    Z_full = (X.astype(np.float64) - mu_full) / sd_full
    A_full = Z_full @ W1_rand + b1_rand
    H_full = np.maximum(A_full, 0, dtype=np.float32)
    H_full_bias = np.hstack([H_full, np.ones((n, 1), np.float32)])

    Y_full = np.zeros((n, C), np.float32)
    Y_full[np.arange(n), y] = 1.0

    W_full = solve_ridge(H_full_bias, Y_full, best_lam)
    W2 = W_full[:H]
    b2 = W_full[H]

    # Write weights
    magic = 0x454C4D31  # '1MLE'
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1_rand.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-elm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: 1 byte class index.
 * Weights format: magic 0x454C4D31, int32 d,H,C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(acc, b1, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        memcpy(scores, b2, C * sizeof(float));
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += ah * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```