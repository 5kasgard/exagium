```hypothesis
label-elm: Extreme Learning Machine with random hidden-layer weights (fixed at train time) and ridge-regression output weights. The 8x8 optdigits pixels are ordinal; a random projection with ReLU captures non-linearities without backprop, giving MLP-like accuracy with a single linear solve. Tuning H (50–500) and ridge (1e-3–1) on the last 20% of train.in selects a compact model. If dev accuracy falls below label-linear (0.9613) or inference cost exceeds label-mlp16 significantly, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED_BASE = 12345
H_CHOICES = [50, 100, 200, 300, 500]
REG_CHOICES = [1e-3, 1e-2, 1e-1, 1.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    n_total = len(X_bytes)
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    # Split: last 20% for tuning
    split = int(0.8 * n_total)
    idx_train = slice(0, split)
    idx_val = slice(split, n_total)
    X_tr, y_tr = X[idx_train], y[idx_train]
    X_val, y_val = X[idx_val], y[idx_val]

    # Normalization on training portion
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X_raw):
        return ((X_raw.astype(np.float32) - mu) / sd)

    X_tr_n = normalize(X_tr)
    X_val_n = normalize(X_val)

    best_acc = -1.0
    best_H = H_CHOICES[0]
    best_reg = REG_CHOICES[0]
    best_seed = SEED_BASE

    for i, H in enumerate(H_CHOICES):
        for j, reg in enumerate(REG_CHOICES):
            seed = SEED_BASE + i * 100 + j
            rng = np.random.default_rng(seed)
            W1 = rng.normal(0, 1, (d, H)).astype(np.float32)
            b1 = rng.normal(0, 1, H).astype(np.float32)

            # Hidden activations
            H_tr = np.maximum(X_tr_n @ W1 + b1, 0, dtype=np.float32)
            H_val = np.maximum(X_val_n @ W1 + b1, 0, dtype=np.float32)

            # Add bias column
            H_tr_aug = np.hstack([H_tr, np.ones((H_tr.shape[0], 1), dtype=np.float32)])
            H_val_aug = np.hstack([H_val, np.ones((H_val.shape[0], 1), dtype=np.float32)])

            # One-hot labels
            Y_tr = np.eye(C, dtype=np.float32)[y_tr]
            Y_val = np.eye(C, dtype=np.float32)[y_val]

            # Ridge regression
            A = H_tr_aug.T @ H_tr_aug
            reg_mat = reg * np.eye(H + 1, dtype=np.float32)
            reg_mat[-1, -1] = 0.0  # don't regularize bias
            B = H_tr_aug.T @ Y_tr
            try:
                W_aug = np.linalg.solve(A + reg_mat, B)
            except np.linalg.LinAlgError:
                continue
            W2 = W_aug[:H]
            b2 = W_aug[H]

            # Validation accuracy
            scores_val = H_val_aug @ W_aug
            pred_val = scores_val.argmax(axis=1)
            acc = (pred_val == y_val).mean()
            if acc > best_acc:
                best_acc = acc
                best_H = H
                best_reg = reg
                best_seed = seed

    # Retrain on full data with best hyperparameters
    mu_full = X.mean(axis=0).astype(np.float32)
    sd_full = X.std(axis=0).astype(np.float32)
    sd_full[sd_full == 0] = 1.0
    X_full_n = ((X.astype(np.float32) - mu_full) / sd_full)

    rng = np.random.default_rng(best_seed)
    W1 = rng.normal(0, 1, (d, best_H)).astype(np.float32)
    b1 = rng.normal(0, 1, best_H).astype(np.float32)

    H_full = np.maximum(X_full_n @ W1 + b1, 0, dtype=np.float32)
    H_full_aug = np.hstack([H_full, np.ones((H_full.shape[0], 1), dtype=np.float32)])
    Y_full = np.eye(C, dtype=np.float32)[y]

    A = H_full_aug.T @ H_full_aug
    reg_mat = best_reg * np.eye(best_H + 1, dtype=np.float32)
    reg_mat[-1, -1] = 0.0
    B = H_full_aug.T @ Y_full
    W_aug = np.linalg.solve(A + reg_mat, B)
    W2 = W_aug[:best_H]
    b2 = W_aug[best_H]

    # Build lookup table T: for each feature j, each byte value v, T[j][v] = ((v - mu)/sd) * W1[j]
    T = np.empty((d, 256, best_H), dtype=np.float32)
    for j in range(d):
        norm_vals = (np.arange(256, dtype=np.float32) - mu_full[j]) / sd_full[j]
        T[j] = norm_vals[:, None] * W1[j]  # (256, H)

    # Write weights.bin
    magic = 0x454C4D01  # 'ELM1'
    header = struct.pack("<4i", magic, d, best_H, C)
    out = header
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x454C4D01) { fprintf(stderr, "bad weights\n"); return 3; }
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
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;

        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            if (ah == 0.0f) continue;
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