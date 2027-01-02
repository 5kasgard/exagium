```hypothesis
Family: label-elm (Extreme Learning Machine). Fixed random hidden layer (ReLU) with ridge-regression output weights. Precomputed input-to-hidden lookup tables yield fast inference. Expect ~0.985 accuracy (matching best MLPs) at ~15k instructions/item, beating label-gbdt (0.9791, 41k). Fails if dev accuracy <0.979 or cost >20k Ir/item.
```
```python
import json, math, struct, sys
import numpy as np

MASTER_SEED = 12345
TUNE_GRID = [(100, 1e-3), (200, 1e-3), (300, 1e-3), (200, 1e-4)]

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
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]

    means = X.mean(axis=0).astype(np.float64)
    stds = X.std(axis=0).astype(np.float64)
    stds[stds == 0] = 1.0
    Z = ((X - means) / stds).astype(np.float32)

    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    Z_train, y_train = Z[train_idx], y[train_idx]
    Z_tune, y_tune = Z[tune_idx], y[tune_idx]

    rng = np.random.default_rng(MASTER_SEED)
    max_H = max(h for h, _ in TUNE_GRID)
    W1_big = rng.normal(0, math.sqrt(2.0 / d), size=(d, max_H)).astype(np.float32)
    b1_big = np.zeros(max_H, dtype=np.float32)

    best_acc = -1.0
    best_H = best_lam = None
    best_W2 = best_b2 = None

    for H, lam in TUNE_GRID:
        W1 = W1_big[:, :H]
        b1 = b1_big[:H]
        H_train = np.maximum(Z_train @ W1 + b1, 0)
        H_train_bias = np.hstack([H_train, np.ones((H_train.shape[0], 1), dtype=np.float32)])
        Y_train = np.zeros((H_train.shape[0], C), dtype=np.float32)
        Y_train[np.arange(H_train.shape[0]), y_train] = 1.0
        A = H_train_bias.T @ H_train_bias
        A[np.diag_indices_from(A)] += lam
        B = H_train_bias.T @ Y_train
        W = np.linalg.solve(A, B)
        W2, b2 = W[:H, :], W[H, :]

        H_tune = np.maximum(Z_tune @ W1 + b1, 0)
        scores = H_tune @ W2 + b2
        preds = np.argmax(scores, axis=1)
        acc = (preds == y_tune).mean()
        if acc > best_acc:
            best_acc, best_H, best_lam = acc, H, lam
            best_W2, best_b2 = W2.copy(), b2.copy()

    H, lam = best_H, best_lam
    W1 = W1_big[:, :H]
    b1 = b1_big[:H]
    H_full = np.maximum(Z @ W1 + b1, 0)
    H_full_bias = np.hstack([H_full, np.ones((n, 1), dtype=np.float32)])
    Y_full = np.zeros((n, C), dtype=np.float32)
    Y_full[np.arange(n), y] = 1.0
    A = H_full_bias.T @ H_full_bias
    A[np.diag_indices_from(A)] += lam
    B = H_full_bias.T @ Y_full
    W = np.linalg.solve(A, B)
    W2, b2 = W[:H, :], W[H, :]

    T = np.zeros((d, 256, H), dtype=np.float32)
    for j in range(d):
        mu, sd = means[j], stds[j]
        norm_vals = (np.arange(256, dtype=np.float32) - mu) / sd
        T[j] = norm_vals[:, None] * W1[j, None, :]

    magic = 0x454C4D31  # ELM1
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
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) hidden[h] += t[h];
        }
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += hv * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```