```hypothesis
Family: label-elm (Extreme Learning Machine). Random fixed hidden layer (ReLU) with ridge regression output.
Why: Provides nonlinear features without backprop; deterministic, fast training (one linear solve), and inference is two matrix multiplies. On small vision tasks like optdigits, ELM often matches MLP accuracy with fewer hidden units, beating GBDT at lower CPU cost.
Failure: If dev accuracy < 0.979 or instructions/item > 40k, the random features are insufficient or hidden size too large.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LAMBDA = 1e-4
H_CANDIDATES = [50, 100, 150, 200]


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
    n = len(X_bytes)
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    # tuning split: last 20% in file order
    tune_size = n // 5
    train_size = n - tune_size
    X_train, X_tune = X[:train_size], X[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]

    # standardize per feature on train
    mu = X_train.mean(axis=0).astype(np.float32)
    sd = X_train.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_train_std = (X_train - mu) / sd
    X_tune_std = (X_tune - mu) / sd

    Y_train = np.eye(C, dtype=np.float32)[y_train]
    Y_tune = np.eye(C, dtype=np.float32)[y_tune]

    rng = np.random.default_rng(SEED)
    best_H = H_CANDIDATES[0]
    best_acc = -1.0
    best_W1 = best_b1 = best_W2 = best_b2 = None

    for H in H_CANDIDATES:
        W1 = rng.normal(0, 1 / math.sqrt(d), size=(d, H)).astype(np.float32)
        b1 = rng.normal(0, 1 / math.sqrt(d), size=H).astype(np.float32)

        H_train = np.maximum(X_train_std @ W1 + b1, 0)
        H_tune = np.maximum(X_tune_std @ W1 + b1, 0)

        H_train_aug = np.column_stack([H_train, np.ones(train_size, dtype=np.float32)])
        H_tune_aug = np.column_stack([H_tune, np.ones(tune_size, dtype=np.float32)])

        A = H_train_aug.T @ H_train_aug
        A.flat[::H + 1] += LAMBDA
        B = H_train_aug.T @ Y_train
        try:
            W2_aug = np.linalg.solve(A, B)
        except np.linalg.LinAlgError:
            W2_aug = np.linalg.lstsq(A, B, rcond=None)[0]

        scores = H_tune_aug @ W2_aug
        pred = scores.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_H = H
            best_W1, best_b1 = W1, b1
            best_W2, best_b2 = W2_aug[:-1, :], W2_aug[-1, :]

    # retrain on all data with best_H
    X_std = (X - mu) / sd
    H_all = np.maximum(X_std @ best_W1 + best_b1, 0)
    H_all_aug = np.column_stack([H_all, np.ones(n, dtype=np.float32)])
    Y_all = np.eye(C, dtype=np.float32)[y]

    A = H_all_aug.T @ H_all_aug
    A.flat[::best_H + 1] += LAMBDA
    B = H_all_aug.T @ Y_all
    W2_aug = np.linalg.solve(A, B)
    best_W2 = W2_aug[:-1, :]
    best_b2 = W2_aug[-1, :]

    # save weights: magic, d, H, C, lambda, mu[d], sd[d], W1[d*H], b1[H], W2[H*C], b2[C]
    magic = 0x454C4D01  # ELM1
    out = struct.pack("<4if", magic, d, best_H, C, LAMBDA)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += best_W1.astype("<f4").tobytes()
    out += best_b1.astype("<f4").tobytes()
    out += best_W2.astype("<f4").tobytes()
    out += best_b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x454C4D01) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    float lambda = *(float *)(hd + 4);
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad dims\n"); return 3; }

    float *pf = (float *)(wb + 20);
    float *mu = pf; pf += d;
    float *sd = pf; pf += d;
    float *W1 = pf; pf += (long)d * H;
    float *b1 = pf; pf += H;
    float *W2 = pf; pf += (long)H * C;
    float *b2 = pf; pf += C;

    long expected = 20 + (long)(d + d + d * H + H + H * C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < d; j++) {
                float val = (xi[j] - mu[j]) / sd[j];
                sum += val * W1[(long)j * H + h];
            }
            hidden[h] = sum > 0 ? sum : 0;
        }

        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```