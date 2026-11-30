```hypothesis
Family: label-lvq (Learning Vector Quantization). LVQ learns a small set of prototypes per class (e.g., 5 per class = 50 prototypes) and classifies by nearest prototype in z-scored feature space. It captures non-linear boundaries with O(prototypes*d) inference cost (here ~3200 ops), far cheaper than k-NN. On optdigits, digits have stroke variations that are locally linear; LVQ should beat label-linear (0.9613). If it fails to exceed label-linear, it means the decision boundaries are essentially linear or the prototype count is too small.
```
```python
"""label-lvq: Learning Vector Quantization for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread. Encodes ordinal features by z-scoring (mean/std from full train).
Tunes prototypes per class (P), learning rate, epochs on last 20% of train.in (file order).
Exports: magic(0x4C565131), d, C, P; float32 mean[d], std[d]; float32 prototypes[C*P][d]."""
import json, math, struct, sys

import numpy as np

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def zscore_encode(X, mean, std):
    return (X - mean) / (std + 1e-8)

def lvq_train(X, y, C, P, lr, epochs, rng):
    n, d = X.shape
    # Initialize prototypes: for each class, pick P random samples from that class
    prototypes = np.zeros((C * P, d), dtype=np.float32)
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=min(P, len(idx)), replace=False)
        prototypes[c * P:(c + 1) * P] = X[chosen]
    # If a class has fewer than P samples, duplicate the last one
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) < P:
            last = prototypes[c * P]
            prototypes[c * P + len(idx):(c + 1) * P] = last

    for epoch in range(epochs):
        order = rng.permutation(n)
        cur_lr = lr * (1.0 - epoch / epochs)
        for i in order:
            x = X[i]
            yy = y[i]
            # Euclidean distances to all prototypes
            diff = prototypes - x  # (C*P, d)
            dist = np.sum(diff * diff, axis=1)
            best = np.argmin(dist)
            best_class = best // P
            if best_class == yy:
                prototypes[best] += cur_lr * (x - prototypes[best])
            else:
                prototypes[best] -= cur_lr * (x - prototypes[best])
    return prototypes

def evaluate(X, y, prototypes, C, P):
    n = X.shape[0]
    diff = X[:, None, :] - prototypes[None, :, :]  # (n, C*P, d)
    dist = np.sum(diff * diff, axis=2)
    best = np.argmin(dist, axis=1)
    pred = best // P
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    rng = np.random.default_rng(SEED)

    # Compute mean/std on full training set (as in label-linear)
    X_float = X_bytes.astype(np.float64)
    mean = X_float.mean(axis=0).astype(np.float32)
    std = X_float.std(axis=0).astype(np.float32)
    X_enc = zscore_encode(X_float, mean, std).astype(np.float32)

    # Tuning split: last 20% in file order
    n = len(X_enc)
    split = int(0.8 * n)
    X_tr, X_val = X_enc[:split], X_enc[split:]
    y_tr, y_val = y[:split], y[split:]

    # Hyperparameter grid
    best_acc = -1.0
    best_params = None
    best_protos = None

    for P in [1, 2, 3, 4, 5, 10]:
        for lr in [0.1, 0.05, 0.01]:
            for epochs in [10, 20, 30, 50]:
                protos = lvq_train(X_tr, y_tr, C, P, lr, epochs, rng)
                acc = evaluate(X_val, y_val, protos, C, P)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (P, lr, epochs)
                    best_protos = protos

    P, lr, epochs = best_params
    # Retrain on full training set with best hyperparameters
    final_protos = lvq_train(X_enc, y, C, P, lr, epochs, rng)

    # Write weights.bin
    magic = 0x4C565131  # "LVQ1"
    header = struct.pack("<4i", magic, d, C, P)
    out = header + mean.tobytes() + std.tobytes() + final_protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (64). Output record: 1 byte class index.
 * Weights format: int32 magic(0x4C565131), d, C, P; float32 mean[d], std[d]; float32 prototypes[C*P][d]. */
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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], P = hd[3];
    if (d <= 0 || C <= 0 || P <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 8L * d + 4L * (long)C * P * d;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *protos = std + d;  // size C*P*d

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_enc = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            x_enc[j] = ((float)xi[j] - mean[j]) / (std[j] + 1e-8f);
        }
        float best_dist = 1e30f;
        int best_idx = 0;
        for (int p = 0; p < C * P; p++) {
            const float *w = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = x_enc[j] - w[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = p;
            }
        }
        unsigned char cls = (unsigned char)(best_idx / P);
        put_rec(stdout, &cls, 1);
    }
    free(x_enc);
    return 0;
}
```