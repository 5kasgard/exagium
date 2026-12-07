```hypothesis
Family: label-lvq (Learning Vector Quantization). Learns a small set of prototypes per class (e.g., 10) on the 64-d pixel vectors (normalized to [0,1]). Competitive learning moves prototypes toward same-class samples and away from others, capturing non-linear boundaries. With ~100 prototypes, inference is fast (100*64 multiply-adds per item). If dev accuracy < 0.961, the family fails to beat label-linear.
```

```python
"""LVQ family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Hyperparameters chosen on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning
P_GRID = [5, 10, 15]
LR_GRID = [0.1, 0.05, 0.02]
EPOCHS_GRID = [20, 30, 40]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def lvq_train(X, y, C, d, P, lr_init, epochs, rng):
    """Train LVQ1, return prototypes (C*P, d) as float32."""
    n = X.shape[0]
    # Initialize prototypes: pick P random samples per class
    prototypes = np.zeros((C * P, d), dtype=np.float32)
    for c in range(C):
        idx = np.where(y == c)[0]
        chosen = rng.choice(idx, size=P, replace=False)
        prototypes[c * P:(c + 1) * P] = X[chosen]
    total_steps = epochs * n
    step = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for idx in order:
            x = X[idx]
            target = y[idx]
            # distances to all prototypes
            diff = prototypes - x
            dists = np.sum(diff * diff, axis=1)
            best = np.argmin(dists)
            best_class = best // P
            lr = lr_init * (1.0 - step / total_steps)
            if best_class == target:
                prototypes[best] += lr * (x - prototypes[best])
            else:
                prototypes[best] -= lr * (x - prototypes[best])
            step += 1
    return prototypes

def evaluate(X, y, prototypes, C, P):
    n = X.shape[0]
    correct = 0
    for i in range(n):
        x = X[i]
        diff = prototypes - x
        dists = np.sum(diff * diff, axis=1)
        best = np.argmin(dists)
        pred = best // P
        if pred == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Normalize to [0,1]
    X = X.astype(np.float32) / 16.0
    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_protos = None
    for P in P_GRID:
        for lr in LR_GRID:
            for epochs in EPOCHS_GRID:
                protos = lvq_train(X_train, y_train, C, d, P, lr, epochs, rng)
                acc = evaluate(X_tune, y_tune, protos, C, P)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (P, lr, epochs)
                    best_protos = protos.copy()
    # Retrain on full data with best params
    P, lr, epochs = best_params
    rng_full = np.random.default_rng(SEED)
    final_protos = lvq_train(X, y, C, d, P, lr, epochs, rng_full)
    # Write weights.bin
    magic = 0x4C565131  # 'LVQ1'
    header = struct.pack("<4i", magic, d, C, P)
    # prototypes as little-endian float32
    proto_bytes = final_protos.astype("<f4").tobytes()
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(proto_bytes)

if __name__ == "__main__":
    main()
```

```c
/* LVQ inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes (0..16), output is one byte class (0..C-1).
 * Weights format: int32 magic(0x4C565131), d, C, P; then C*P*d float32 prototypes. */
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
    if (C < 1 || C > 256 || P < 1 || d < 1) { fprintf(stderr, "bad header values\n"); return 3; }
    long proto_count = (long)C * P;
    long expected = 16 + proto_count * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    const float *protos = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_vec = malloc(d * sizeof(float));
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) in_vec[j] = xi[j] / 16.0f;
        float best_dist = 1e30f;
        int best_proto = 0;
        for (long p = 0; p < proto_count; p++) {
            const float *proto = protos + p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = in_vec[j] - proto[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_proto = p;
            }
        }
        out_byte = (unsigned char)(best_proto / P);
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```