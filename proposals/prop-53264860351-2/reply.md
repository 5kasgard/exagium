```hypothesis
Family: label-elm (Extreme Learning Machine). Fixed random hidden layer (ReLU) with ridge-regression output weights, trained analytically on z-scored 8x8 pixels. Chooses hidden size H in {32,64,128} and lambda in {1e-4,1e-3,1e-2} on the last 20% tuning split, then refits on all training data. Exports standard TBL1 format (shared with label-linear/label-mlp16) for fast table-lookup inference. Expected to reach ~0.985 accuracy at ~7000 instructions/item by avoiding iterative optimization and using a moderately wide random projection. Failure: accuracy <0.975 or cost >15000 Ir/item.
```
```python
"""label-elm: Extreme Learning Machine for label tasks with fixed-size byte items.
Random hidden layer (fixed seed), ridge regression output. Chooses H, lambda on tuning split (last 20%).
Exports same TBL1 format as label-linear: magic, d, H, C; T[d][256][H]; b1[H]; W2[H][C]; b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
H_CANDIDATES = [32, 64, 128]
LAMBDA_CANDIDATES = [1e-4, 1e-3, 1e-2]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n_all = X_all.shape[0]

    # Tuning split: last 20% in file order
    n_tune = n_all // 5
    n_train = n_all - n_tune
    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_tune, y_tune = X_all[n_train:], y_all[n_train:]

    # Normalize per feature (ordinal) on training set
    d = X_train.shape[1]
    mu = X_train.mean(axis=0).astype(np.float64)
    sigma = X_train.std(axis=0).astype(np.float64)
    sigma[sigma == 0] = 1.0

    def encode(X):
        return ((X.astype(np.float64) - mu) / sigma).astype(np.float32)

    Z_train = encode(X_train)
    Z_tune = encode(X_tune)

    Y_train = np.eye(C, dtype=np.float32)[y_train]
    Y_tune = np.eye(C, dtype=np.float32)[y_tune]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_H = H_CANDIDATES[0]
    best_lambda = LAMBDA_CANDIDATES[0]
    best_W1 = None
    best_b1 = None
    best_W2 = None
    best_b2 = None

    for H in H_CANDIDATES:
        scale = math.sqrt(6.0 / (d + H))
        W1 = (rng.uniform(-1, 1, (d, H)) * scale).astype(np.float32)
        b1 = (rng.uniform(-1, 1, H) * scale).astype(np.float32)

        H_train = np.maximum(Z_train @ W1 + b1, 0)
        H_tune = np.maximum(Z_tune @ W1 + b1, 0)

        for lam in LAMBDA_CANDIDATES:
            H_train_aug = np.hstack([H_train, np.ones((n_train, 1), dtype=np.float32)])
            H_tune_aug = np.hstack([H_tune, np.ones((n_tune, 1), dtype=np.float32)])

            A = H_train_aug.T @ H_train_aug
            for i in range(H):
                A[i, i] += lam
            B = H_train_aug.T @ Y_train

            try:
                W2_aug = np.linalg.solve(A, B)
            except np.linalg.LinAlgError:
                W2_aug = np.linalg.lstsq(A, B, rcond=None)[0]

            W2 = W2_aug[:H, :]
            b2 = W2_aug[H, :]

            scores = H_tune_aug @ W2_aug
            pred = scores.argmax(axis=1)
            acc = (pred == y_tune).mean()

            if acc > best_acc:
                best_acc = acc
                best_H = H
                best_lambda = lam
                best_W1 = W1.copy()
                best_b1 = b1.copy()
                best_W2 = W2.copy()
                best_b2 = b2.copy()

    print(f"Selected H={best_H}, lambda={best_lambda}, tune_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on all data
    Z_all = encode(X_all)
    Y_all = np.eye(C, dtype=np.float32)[y_all]

    H_all = np.maximum(Z_all @ best_W1 + best_b1, 0)
    H_all_aug = np.hstack([H_all, np.ones((n_all, 1), dtype=np.float32)])

    A = H_all_aug.T @ H_all_aug
    for i in range(best_H):
        A[i, i] += best_lambda
    B = H_all_aug.T @ Y_all

    W2_aug = np.linalg.solve(A, B)
    final_W2 = W2_aug[:best_H, :]
    final_b2 = W2_aug[best_H, :]

    # Build lookup tables T[j, v, h] = ((v - mu_j) / sigma_j) * W1[j, h]
    T_list = []
    for j in range(d):
        vals = (np.arange(256, dtype=np.float64) - mu[j]) / sigma[j]
        E = vals[:, None].astype(np.float32)
        T_j = E @ best_W1[j:j+1, :]
        T_list.append(T_j.astype(np.float32))

    T_stack = np.stack(T_list)

    out = struct.pack("<4i", 0x54424C31, d, best_H, C)
    out += T_stack.astype("<f4").tobytes()
    out += best_b1.astype("<f4").tobytes()
    out += final_W2.astype("<f4").tobytes()
    out += final_b2.astype("<f4").tobytes()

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