```hypothesis
Family: label-lvq (Learning Vector Quantization). LVQ learns a small set of prototypes per class (e.g., 3-5) and classifies by nearest prototype. On optdigits, non-linear class boundaries should be captured better than linear models, while inference stays cheap: only 30-50 prototypes × 64 features = ~2000-3000 multiply-adds per item. If dev accuracy ≤ 0.965 or instructions/item > 10000, the hypothesis fails.
```
```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-threaded. Normalizes ordinal features (z-score).
Tunes K (prototypes/class), lr0, epochs on last 20% of train.in, then trains on all.
Weights: magic(0x4C565131), d, C, K, mean[d], std[d], proto[C*K][d] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
GRID = {"K": [1, 3, 5], "lr0": [0.1, 0.05, 0.01], "epochs": [20, 30, 50]}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1.0
    return (X - mean) / std, mean, std


def lvq_train(X, y, C, K, lr0, epochs, rng):
    n, d = X.shape
    # init prototypes: K random samples per class
    protos = np.zeros((C * K, d), np.float32)
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        rng.shuffle(idx)
        protos[c * K:(c + 1) * K] = X[idx[:K]]
    for ep in range(epochs):
        lr = lr0 * (1.0 - ep / epochs)
        order = rng.permutation(n)
        for i in order:
            x = X[i]
            dists = np.sum((protos - x) ** 2, axis=1)
            j = int(np.argmin(dists))
            pc = j // K
            if pc == y[i]:
                protos[j] += lr * (x - protos[j])
            else:
                protos[j] -= lr * (x - protos[j])
    return protos


def evaluate(X, y, protos, C, K):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        dists = np.sum((protos - X[i]) ** 2, axis=1)
        pred = int(np.argmin(dists)) // K
        if pred == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    # normalize on training portion
    X_tr_n, mean, std = normalize(X_tr.astype(np.float32))
    X_va_n, _, _ = normalize(X_va.astype(np.float32), mean, std)

    best_acc, best_cfg, best_protos = -1, None, None
    for K in GRID["K"]:
        for lr0 in GRID["lr0"]:
            for epochs in GRID["epochs"]:
                protos = lvq_train(X_tr_n, y_tr, C, K, lr0, epochs, rng)
                acc = evaluate(X_va_n, y_va, protos, C, K)
                if acc > best_acc:
                    best_acc, best_cfg, best_protos = acc, (K, lr0, epochs), protos.copy()

    K, lr0, epochs = best_cfg
    # retrain on all data
    X_all_n, mean, std = normalize(X.astype(np.float32))
    final_protos = lvq_train(X_all_n, y, C, K, lr0, epochs, rng)

    # pack weights
    MAGIC = 0x4C565131
    hdr = struct.pack("<4i", MAGIC, d, C, K)
    mean_b = mean.astype("<f4").tobytes()
    std_b = std.astype("<f4").tobytes()
    proto_b = final_protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + mean_b + std_b + proto_b)


if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output: 1 byte class (argmin squared Euclidean distance to prototypes).
 * Weights: magic(0x4C565131), d, C, K, mean[d], std[d], proto[C*K][d] (all float32 little-endian). */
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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2], K = (int)hd[3];
    if (d <= 0 || C <= 0 || C > 256 || K <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L * d * 2 + 4L * (long)C * K * d;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *proto = std + d;
    int PK = C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    unsigned char out_rec[1];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        float best_dist = 1e30f; int best_idx = 0;
        for (int p = 0; p < PK; p++) {
            const float *pr = proto + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xn[j] - pr[j];
                dist += diff * diff;
            }
            if (dist < best_dist) { best_dist = dist; best_idx = p; }
        }
        out_rec[0] = (unsigned char)(best_idx / K);
        put_rec(stdout, out_rec, 1);
    }
    return 0;
}
```