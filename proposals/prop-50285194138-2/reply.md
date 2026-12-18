```hypothesis
Family: label-lvq (Learning Vector Quantization). LVQ learns prototypes per class and classifies by nearest prototype. It is more expressive than linear models but cheaper than MLPs/GBDTs. On optdigits, prototypes capture digit shapes. We expect >0.9791 accuracy at <41743 Ir/item. If accuracy <=0.9791 or cost >=41743, the hypothesis fails.
```

```python
"""LVQ family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: fixed seed, single thread. Uses last 20% of train.in for tuning."""
import json, math, struct, sys

import numpy as np

SEED = 1
TUNE_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def lvq_train(X, y, n_proto_per_class, lr, epochs, rng):
    """Train LVQ1. Returns prototypes (n_proto, d) and labels (n_proto)."""
    n, d = X.shape
    classes = np.unique(y)
    C = len(classes)
    # Initialize prototypes: class means + small noise
    prototypes = []
    proto_labels = []
    for c in classes:
        class_mean = X[y == c].mean(axis=0)
        for _ in range(n_proto_per_class):
            proto = class_mean + rng.normal(0, 0.01, d)
            prototypes.append(proto)
            proto_labels.append(c)
    prototypes = np.array(prototypes, dtype=np.float32)
    proto_labels = np.array(proto_labels, dtype=np.uint8)
    n_proto = len(prototypes)

    for _ in range(epochs):
        order = rng.permutation(n)
        for idx in order:
            x = X[idx]
            # find nearest prototype
            dists = np.sum((prototypes - x) ** 2, axis=1)
            nearest = np.argmin(dists)
            if proto_labels[nearest] == y[idx]:
                prototypes[nearest] += lr * (x - prototypes[nearest])
            else:
                prototypes[nearest] -= lr * (x - prototypes[nearest])
    return prototypes, proto_labels

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    n = X_all.shape[0]
    split = int(n * (1 - TUNE_FRAC))
    X_train, X_val = X_all[:split], X_all[split:]
    y_train, y_val = y_all[:split], y_all[split:]

    # Standardize using training set statistics
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    rng = np.random.default_rng(SEED)

    # Hyperparameter grid
    best_acc = -1
    best_params = None
    best_prototypes = None
    best_labels = None

    for nppc in [1, 2, 3, 4, 5]:
        for lr in [0.1, 0.05, 0.02]:
            for epochs in [10, 20, 30]:
                prototypes, labels = lvq_train(X_train, y_train, nppc, lr, epochs, rng)
                # Validate
                dists = np.sum((prototypes[:, None, :] - X_val[None, :, :]) ** 2, axis=2)
                nearest = np.argmin(dists, axis=0)
                preds = labels[nearest]
                acc = (preds == y_val).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_params = (nppc, lr, epochs)
                    best_prototypes = prototypes.copy()
                    best_labels = labels.copy()

    # Retrain on all data with best hyperparameters
    X_all_std = (X_all - mean) / std
    nppc, lr, epochs = best_params
    prototypes, labels = lvq_train(X_all_std, y_all, nppc, lr, epochs, rng)

    # Write weights.bin
    n_proto = len(prototypes)
    magic = 0x4C565131  # 'LVQ1'
    header = struct.pack("<4I", magic, d, n_proto, C)
    proto_bytes = prototypes.astype("<f4").tobytes()
    label_bytes = labels.astype("<u1").tobytes()
    mean_bytes = mean.astype("<f4").tobytes()
    std_bytes = std.astype("<f4").tobytes()
    out = header + proto_bytes + label_bytes + mean_bytes + std_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* LVQ inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index. */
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
    uint32_t d = hd[1], n_proto = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }

    // Expected size: header(16) + prototypes(n_proto*d*4) + labels(n_proto) + mean(d*4) + std(d*4)
    long expected = 16 + (long)n_proto * d * 4 + n_proto + (long)d * 4 + (long)d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *prototypes = (const float *)(hd + 4);
    const unsigned char *labels = (const unsigned char *)(prototypes + (long)n_proto * d);
    const float *mean = (const float *)(labels + n_proto);
    const float *std = mean + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_std = malloc(d * sizeof(float));
    float *dists = malloc(n_proto * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        // Standardize
        for (uint32_t j = 0; j < d; j++) {
            x_std[j] = (xi[j] - mean[j]) / std[j];
        }
        // Compute squared Euclidean distances
        for (uint32_t p = 0; p < n_proto; p++) {
            float sum = 0.0f;
            const float *proto = prototypes + (long)p * d;
            for (uint32_t j = 0; j < d; j++) {
                float diff = x_std[j] - proto[j];
                sum += diff * diff;
            }
            dists[p] = sum;
        }
        // Find nearest
        uint32_t best = 0;
        for (uint32_t p = 1; p < n_proto; p++) {
            if (dists[p] < dists[best]) best = p;
        }
        unsigned char out = labels[best];
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```