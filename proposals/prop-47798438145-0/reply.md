```hypothesis
Family: label-lvq (Learning Vector Quantization). LVQ learns a small set of prototypes per class, moving them toward same-class samples and away from others. For 8x8 digit images (64 ordinal features), prototypes capture non-linear class boundaries efficiently with few parameters. Deterministic training (fixed seed), single-threaded, O(P*C*d) inference where P=prototypes/class (tuned on last 20% of train). Expected to beat label-linear (0.9613) by modeling local structure like k-NN but with 100x fewer distance computations. Failure if dev accuracy < 0.965 or Ir/item > 20000 (vs mlp16's 8685).
```
```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights: magic 0x4C565131, d, C, P, mean[d], std[d], proto[C*P][d] (float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_EPOCHS = 50
INIT_LR = 0.1
LR_DECAY = 0.99
CANDIDATE_P = [2, 3, 4, 5, 6, 8]  # prototypes per class to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def standardize(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0, dtype=np.float64)
    if std is None:
        std = X.std(axis=0, dtype=np.float64)
        std[std == 0] = 1.0
    return (X - mean) / std, mean.astype(np.float32), std.astype(np.float32)


def lvq_train(Z, y, C, P, rng, epochs=MAX_EPOCHS, lr=INIT_LR, decay=LR_DECAY):
    """LVQ1: initialize P prototypes per class from class samples, then update."""
    d = Z.shape[1]
    n = Z.shape[0]
    protos = np.zeros((C * P, d), np.float32)
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) < P:
            chosen = rng.choice(idx, size=P, replace=True)
        else:
            chosen = rng.choice(idx, size=P, replace=False)
        protos[c * P:(c + 1) * P] = Z[chosen].astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for i in order:
            z = Z[i]
            dists = np.sum((protos - z) ** 2, axis=1)
            best = int(np.argmin(dists))
            best_class = best // P
            true_class = int(y[i])
            if best_class == true_class:
                protos[best] += lr * (z - protos[best])
            else:
                protos[best] -= lr * (z - protos[best])
        lr *= decay
    return protos


def evaluate(Z, y, protos, C, P):
    n = Z.shape[0]
    correct = 0
    for i in range(n):
        dists = np.sum((protos - Z[i]) ** 2, axis=1)
        pred = int(np.argmin(dists)) // P
        if pred == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Split: last 20% for tuning, rest for training
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # Standardize on training portion
    Z_train, mean, std = standardize(X_train.astype(np.float64))
    Z_tune = standardize(X_tune.astype(np.float64), mean, std)[0]

    rng = np.random.default_rng(SEED)

    # Tune P
    best_P, best_acc = CANDIDATE_P[0], -1.0
    for P in CANDIDATE_P:
        protos = lvq_train(Z_train, y_train, C, P, rng)
        acc = evaluate(Z_tune, y_tune, protos, C, P)
        if acc > best_acc:
            best_acc, best_P = acc, P

    # Retrain on all data with best P
    Z_all, mean, std = standardize(X.astype(np.float64))
    rng_final = np.random.default_rng(SEED)  # reset for reproducibility
    protos = lvq_train(Z_all, y, C, best_P, rng_final)

    # Write weights
    magic = 0x4C565131  # "LVQ1"
    hdr = struct.pack("<4i", magic, d, C, best_P)
    out = hdr + mean.tobytes() + std.tobytes() + protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmin Euclidean distance to prototypes).
 * Weights format: magic(0x4C565131), d, C, P, mean[d], std[d], proto[C*P][d] (all float32 LE). */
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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], P = hd[3];
    if (d != 64 || C != 10 || P < 1 || P > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    int nproto = C * P;
    long expected = 16L + 4L * d * 2 + 4L * nproto * d;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *proto = std + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *zbuf = malloc(sizeof(float) * d);
    float *dists = malloc(sizeof(float) * nproto);
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            zbuf[j] = (xi[j] - mean[j]) / std[j];
        }
        float best_dist = 1e30f;
        int best_idx = 0;
        for (int p = 0; p < nproto; p++) {
            const float *pr = proto + (long)p * d;
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = zbuf[j] - pr[j];
                sum += diff * diff;
            }
            if (sum < best_dist) {
                best_dist = sum;
                best_idx = p;
            }
        }
        out_byte = (unsigned char)(best_idx / P);
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```