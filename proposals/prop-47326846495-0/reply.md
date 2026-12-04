```hypothesis
Family: label-elm (Extreme Learning Machine). Random first-layer weights (fixed seed) with ReLU, then ridge-regressed output layer. Optdigits is small, low-dimensional, and benefits from non-linear features; ELM trains instantly (no backprop) and matches MLP accuracy with fewer epochs. Hyperparameters (H, λ) chosen on last 20% of train. If dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed seeds for reproducibility
SEED_W = 12345
SEED_TRAIN = 1
# Hyperparameter grid (will be evaluated on tuning split)
H_CHOICES = [16, 32, 64, 128]
LAMBDA_CHOICES = [1e-4, 1e-3, 1e-2, 1e-1]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape

    # --- encoding: ordinal z-score per feature (same as label-linear) ---
    mu = np.zeros(d, dtype=np.float64)
    sd = np.zeros(d, dtype=np.float64)
    for j in range(d):
        v = X_bytes[:, j].astype(np.float64)
        mu[j] = v.mean()
        sd[j] = v.std()
        if sd[j] == 0:
            sd[j] = 1.0
    X = ((X_bytes.astype(np.float64) - mu) / sd).astype(np.float32)

    # --- split: last 20% for tuning (file order) ---
    split = n - n // 5
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # One-hot labels for ridge regression
    Y_tr = np.zeros((len(y_tr), C), dtype=np.float32)
    Y_tr[np.arange(len(y_tr)), y_tr] = 1.0
    Y_val = np.zeros((len(y_val), C), dtype=np.float32)
    Y_val[np.arange(len(y_val)), y_val] = 1.0

    best_acc = -1.0
    best_H = H_CHOICES[0]
    best_lam = LAMBDA_CHOICES[0]
    best_W1 = None
    best_b1 = None
    best_W2_aug = None

    for H in H_CHOICES:
        # deterministic random weights for this H
        rng = np.random.default_rng(SEED_W + H)
        W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
        b1 = np.zeros(H, dtype=np.float32)

        # hidden activations for training portion
        H_tr = np.maximum(X_tr @ W1 + b1, 0, dtype=np.float32)
        H_tr_aug = np.hstack([H_tr, np.ones((len(y_tr), 1), dtype=np.float32)])  # add bias column

        for lam in LAMBDA_CHOICES:
            # ridge regression: (H_aug^T H_aug + λI) W = H_aug^T Y
            A = H_tr_aug.T @ H_tr_aug
            A[np.diag_indices_from(A)] += lam
            B = H_tr_aug.T @ Y_tr
            try:
                W2_aug = np.linalg.solve(A, B).astype(np.float32)  # (H+1) x C
            except np.linalg.LinAlgError:
                continue

            # validation
            H_val = np.maximum(X_val @ W1 + b1, 0, dtype=np.float32)
            H_val_aug = np.hstack([H_val, np.ones((len(y_val), 1), dtype=np.float32)])
            scores = H_val_aug @ W2_aug
            pred = scores.argmax(axis=1)
            acc = (pred == y_val).mean()
            if acc > best_acc:
                best_acc = acc
                best_H = H
                best_lam = lam
                best_W1 = W1.copy()
                best_b1 = b1.copy()
                best_W2_aug = W2_aug.copy()

    # --- retrain on full training set with best hyperparameters ---
    rng = np.random.default_rng(SEED_W + best_H)
    W1 = (rng.uniform(-1, 1, (d, best_H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(best_H, dtype=np.float32)
    H_full = np.maximum(X @ W1 + b1, 0, dtype=np.float32)
    H_full_aug = np.hstack([H_full, np.ones((n, 1), dtype=np.float32)])
    Y_full = np.zeros((n, C), dtype=np.float32)
    Y_full[np.arange(n), y] = 1.0
    A = H_full_aug.T @ H_full_aug
    A[np.diag_indices_from(A)] += best_lam
    B = H_full_aug.T @ Y_full
    W2_aug = np.linalg.solve(A, B).astype(np.float32)  # (H+1) x C

    # --- build per-byte lookup tables for first layer (same format as label-linear) ---
    # T[j][v] = ((v - mu[j]) / sd[j]) * W1[j]   for v in 0..255, shape (d, 256, H)
    T = np.zeros((d, 256, best_H), dtype=np.float32)
    for j in range(d):
        norm_vals = (np.arange(256, dtype=np.float32) - mu[j]) / sd[j]
        T[j] = norm_vals[:, None] * W1[j]  # (256, H)

    # --- write weights.bin ---
    # magic 0x454C4D31 ('ELM1' little-endian), d, H, C
    header = struct.pack("<4i", 0x454C4D31, d, best_H, C)
    # T is (d, 256, H) -> flatten as d*256*H floats
    body = T.astype("<f4").tobytes()
    body += best_b1.astype("<f4").tobytes()
    body += best_W2_aug.astype("<f4").tobytes()  # (H+1)*C floats
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* ELM family for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class index.
 * Weights format: magic(0x454C4D31), d, H, C; then T[d][256][H] float32, b1[H], W2[(H+1)][C] float32. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x454C4D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)(H + 1) * C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;                 // (H+1) x C row-major
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *acc = (float *)malloc(sizeof(float) * H);
    float *scores = (float *)malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(acc, b1, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        // ReLU
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;

        // output layer: scores = [acc, 1] * W2
        for (int c = 0; c < C; c++) scores[c] = W2[(long)H * C + c]; // bias row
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