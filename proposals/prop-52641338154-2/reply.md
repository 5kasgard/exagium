```hypothesis
ELM (Extreme Learning Machine) with ReLU hidden units and ridge-regularized output weights. Random input weights (fixed seed) provide nonlinear feature expansion; only output weights are learned via closed-form ridge regression, making training extremely fast and deterministic. On this small, low-dimensional ordinal dataset, a moderately sized hidden layer (100-500 units) should capture sufficient nonlinearity to beat GBDT (0.9791) while inference costs only ~d*H + H*C multiply-adds (≈15k ops for H=200), far below GBDT's 41k instructions/item. Failure would show as dev accuracy ≤0.979 or instruction count ≥40k.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 12345
H_CHOICES = [100, 200, 300, 400, 500]
LAMBDA_CHOICES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
TUNING_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_fit(X):
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    return mu, sd


def zscore_apply(X, mu, sd):
    return (X - mu) / sd


def relu(x):
    return np.maximum(x, 0, dtype=np.float32)


def solve_ridge(H, Y, lam):
    # (H^T H + lam I) W = H^T Y
    HTH = H.T @ H
    np.fill_diagonal(HTH, HTH.diagonal() + lam)
    HTY = H.T @ Y
    W = np.linalg.solve(HTH, HTY)
    return W.astype(np.float32)


def accuracy(H, W, b, X, y):
    scores = relu(X @ W + b) @ W_out + b_out
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_all.shape
    C = card["classes"]

    # Split for tuning: last 20% in file order
    split = int(n * (1 - TUNING_FRAC))
    X_tr, X_val = X_all[:split], X_all[split:]
    y_tr, y_val = y_all[:split], y_all[split:]

    # One-hot for training
    Y_tr = np.zeros((len(y_tr), C), np.float32)
    Y_tr[np.arange(len(y_tr)), y_tr] = 1.0
    Y_val = np.zeros((len(y_val), C), np.float32)
    Y_val[np.arange(len(y_val)), y_val] = 1.0

    # Normalize on training split
    mu, sd = zscore_fit(X_tr)
    X_tr_n = zscore_apply(X_tr, mu, sd)
    X_val_n = zscore_apply(X_val, mu, sd)

    best_acc = -1.0
    best_H = H_CHOICES[0]
    best_lam = LAMBDA_CHOICES[0]
    best_W = None
    best_b = None
    best_W_out = None
    best_b_out = None

    for H in H_CHOICES:
        # Deterministic random weights per H
        rng = np.random.default_rng(SEED + H)
        W = (rng.standard_normal((d, H), dtype=np.float32) * math.sqrt(2.0 / d)).astype(np.float32)
        b = np.zeros(H, np.float32)

        H_tr = relu(X_tr_n @ W + b)
        H_val = relu(X_val_n @ W + b)

        for lam in LAMBDA_CHOICES:
            W_out = solve_ridge(H_tr, Y_tr, lam)
            b_out = Y_tr.mean(axis=0) - H_tr.mean(axis=0) @ W_out  # bias correction
            # Evaluate
            scores = H_val @ W_out + b_out
            pred = scores.argmax(axis=1)
            acc = (pred == y_val).mean()
            if acc > best_acc:
                best_acc = acc
                best_H = H
                best_lam = lam
                best_W = W.copy()
                best_b = b.copy()
                best_W_out = W_out.copy()
                best_b_out = b_out.copy()

    # Retrain on full data with best H, lambda
    mu_full, sd_full = zscore_fit(X_all)
    X_all_n = zscore_apply(X_all, mu_full, sd_full)

    rng = np.random.default_rng(SEED + best_H)
    W = (rng.standard_normal((d, best_H), dtype=np.float32) * math.sqrt(2.0 / d)).astype(np.float32)
    b = np.zeros(best_H, np.float32)

    H_all = relu(X_all_n @ W + b)
    Y_all = np.zeros((n, C), np.float32)
    Y_all[np.arange(n), y_all] = 1.0

    W_out = solve_ridge(H_all, Y_all, best_lam)
    b_out = Y_all.mean(axis=0) - H_all.mean(axis=0) @ W_out

    # Pack weights: magic, d, H, C, mu[d], sd[d], W[d*H], b[H], W_out[H*C], b_out[C]
    magic = 0x454C4D01  # "ELM\x01"
    out = struct.pack("<4i", magic, d, best_H, C)
    out += mu_full.astype("<f4").tobytes()
    out += sd_full.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()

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
    if (nw < 16 || hd[0] != 0x454C4D01) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (2L * d + (long)d * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W = sd + d;
    const float *b = W + (long)d * H;
    const float *W_out = b + H;
    const float *b_out = W_out + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and compute hidden layer (ReLU)
        for (int h = 0; h < H; h++) {
            float sum = b[h];
            for (int j = 0; j < d; j++) {
                float xn = (xi[j] - mu[j]) / sd[j];
                sum += xn * W[(long)j * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W_out[(long)h * C + c];
            }
            scores[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```