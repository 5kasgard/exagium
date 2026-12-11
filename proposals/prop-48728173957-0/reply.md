```hypothesis
Family: label-elm (Extreme Learning Machine). A single-hidden-layer network with fixed random input weights (He init, seed=1) and only the output layer trained via ridge regression. ReLU activation, z-scored inputs. Hyperparameters (hidden size H in {32,64,128}, L2 lambda in {1e-4,1e-3,1e-2,1e-1}) chosen on the last 20% tuning split, then retrained on all data. Expected to beat label-linear (0.9613) by capturing non-linearities with minimal inference cost (~2k MACs/item vs 640 for linear). Failure if dev accuracy <= 0.9613 or instructions/item > 2x label-linear.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
H_CHOICES = [32, 64, 128]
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    tune_size = n // 5
    train_size = n - tune_size
    idx_train = slice(0, train_size)
    idx_tune = slice(train_size, n)

    X_train, y_train = X[idx_train], y[idx_train]
    X_tune, y_tune = X[idx_tune], y[idx_tune]

    Y_train = np.eye(C, dtype=np.float32)[y_train]
    Y_tune = np.eye(C, dtype=np.float32)[y_tune]

    best_acc = -1.0
    best_H = H_CHOICES[0]
    best_lambda = LAMBDA_CHOICES[0]
    best_mean = None
    best_std = None
    best_W_in = None
    best_b_in = None
    best_W_out = None
    best_b_out = None

    for H in H_CHOICES:
        rng = np.random.default_rng(SEED + H)
        W_in = (rng.standard_normal((d, H)) * math.sqrt(2.0 / d)).astype(np.float32)
        b_in = np.zeros(H, dtype=np.float32)

        for lam in LAMBDA_CHOICES:
            mean = X_train.mean(axis=0).astype(np.float32)
            std = X_train.std(axis=0).astype(np.float32)
            std[std == 0] = 1.0

            X_train_norm = ((X_train - mean) / std).astype(np.float32)
            X_tune_norm = ((X_tune - mean) / std).astype(np.float32)

            H_train = np.maximum(X_train_norm @ W_in + b_in, 0, dtype=np.float32)
            H_tune = np.maximum(X_tune_norm @ W_in + b_in, 0, dtype=np.float32)

            H_train_aug = np.hstack([H_train, np.ones((H_train.shape[0], 1), dtype=np.float32)])
            H_tune_aug = np.hstack([H_tune, np.ones((H_tune.shape[0], 1), dtype=np.float32)])

            A = H_train_aug.T @ H_train_aug
            np.fill_diagonal(A, A.diagonal() + lam)
            A[-1, -1] -= lam
            B = H_train_aug.T @ Y_train

            try:
                W_aug = np.linalg.solve(A, B)
            except np.linalg.LinAlgError:
                continue

            W_out = W_aug[:H]
            b_out = W_aug[H]

            scores = H_tune_aug @ W_aug
            pred = scores.argmax(axis=1)
            acc = (pred == y_tune).mean()

            if acc > best_acc:
                best_acc = acc
                best_H = H
                best_lambda = lam
                best_mean = mean
                best_std = std
                best_W_in = W_in.copy()
                best_b_in = b_in.copy()
                best_W_out = W_out.copy()
                best_b_out = b_out.copy()

    print(f"Best H={best_H}, lambda={best_lambda}, tune_acc={best_acc:.4f}", file=sys.stderr)

    rng = np.random.default_rng(SEED + best_H)
    W_in = (rng.standard_normal((d, best_H)) * math.sqrt(2.0 / d)).astype(np.float32)
    b_in = np.zeros(best_H, dtype=np.float32)

    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    X_norm = ((X - mean) / std).astype(np.float32)
    Y_full = np.eye(C, dtype=np.float32)[y]

    H_full = np.maximum(X_norm @ W_in + b_in, 0, dtype=np.float32)
    H_full_aug = np.hstack([H_full, np.ones((n, 1), dtype=np.float32)])

    A = H_full_aug.T @ H_full_aug
    np.fill_diagonal(A, A.diagonal() + best_lambda)
    A[-1, -1] -= best_lambda
    B = H_full_aug.T @ Y_full
    W_aug = np.linalg.solve(A, B)

    W_out = W_aug[:best_H]
    b_out = W_aug[best_H]

    MAGIC = 0x314D4C45
    out = struct.pack("<4i", MAGIC, d, best_H, C)
    out += best_mean.astype("<f4").tobytes()
    out += best_std.astype("<f4").tobytes()
    out += best_W_in.astype("<f4").tobytes()
    out += best_b_in.astype("<f4").tobytes()
    out += best_W_out.astype("<f4").tobytes()
    out += best_b_out.astype("<f4").tobytes()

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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x314D4C45) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected_floats = 2L*d + (long)d*H + H + (long)H*C + C;
    long expected_bytes = 16 + 4L * expected_floats;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W_in = std + d;
    const float *b_in = W_in + (long)d * H;
    const float *W_out = b_in + H;
    const float *b_out = W_out + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < H; j++) {
            float sum = b_in[j];
            for (int i_feat = 0; i_feat < d; i_feat++) {
                float x_norm = (xi[i_feat] - mean[i_feat]) / std[i_feat];
                sum += x_norm * W_in[(long)i_feat * H + j];
            }
            hidden[j] = sum > 0.0f ? sum : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) {
                sum += hidden[j] * W_out[(long)j * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```