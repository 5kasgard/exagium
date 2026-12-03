```hypothesis
Family: label-lvq (Learning Vector Quantization). It learns a small set of prototypes per class (e.g., 5 per class) and classifies by nearest prototype. This adds non-linearity while keeping inference fast (50 prototypes × 64 dims). It should beat label-linear (0.9613) on optdigits because the data has non-linear structure. If it fails to exceed label-linear, it suggests the dataset is nearly linearly separable or the prototype count is insufficient.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
GRID = [
    {"n_proto": 3, "lr": 0.1, "epochs": 20},
    {"n_proto": 5, "lr": 0.1, "epochs": 20},
    {"n_proto": 7, "lr": 0.1, "epochs": 20},
    {"n_proto": 5, "lr": 0.05, "epochs": 20},
    {"n_proto": 5, "lr": 0.2, "epochs": 20},
]

MAGIC = 0x4C565131  # "LVQ1" little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_lvq(X, y, n_proto_per_class, lr, epochs, rng):
    classes = np.unique(y)
    prototypes = []
    proto_labels = []
    for c in classes:
        idx = np.where(y == c)[0]
        chosen = rng.choice(idx, n_proto_per_class, replace=False)
        prototypes.append(X[chosen].astype(np.float32))
        proto_labels.append(np.full(n_proto_per_class, c, dtype=np.uint8))
    prototypes = np.vstack(prototypes)  # (n_proto, 64)
    proto_labels = np.concatenate(proto_labels)
    n_proto = len(prototypes)
    for epoch in range(epochs):
        order = rng.permutation(len(X))
        for i in order:
            x = X[i].astype(np.float32)
            y_true = y[i]
            dists = np.sum((prototypes - x) ** 2, axis=1)
            nearest = np.argmin(dists)
            if proto_labels[nearest] == y_true:
                prototypes[nearest] += lr * (x - prototypes[nearest])
            else:
                prototypes[nearest] -= lr * (x - prototypes[nearest])
        lr *= 0.9
    return prototypes, proto_labels

def evaluate(X, y, prototypes, proto_labels):
    correct = 0
    for i in range(len(X)):
        x = X[i].astype(np.float32)
        dists = np.sum((prototypes - x) ** 2, axis=1)
        pred = proto_labels[np.argmin(dists)]
        if pred == y[i]:
            correct += 1
    return correct / len(X)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n = len(X)
    split = int(n * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    best_acc = -1
    best_params = None
    best_prototypes = None
    best_proto_labels = None

    for params in GRID:
        rng = np.random.default_rng(SEED)
        prototypes, proto_labels = train_lvq(X_train, y_train, params["n_proto"], params["lr"], params["epochs"], rng)
        acc = evaluate(X_tune, y_tune, prototypes, proto_labels)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_prototypes = prototypes
            best_proto_labels = proto_labels

    # Retrain on full data with best params
    rng = np.random.default_rng(SEED)
    prototypes, proto_labels = train_lvq(X, y, best_params["n_proto"], best_params["lr"], best_params["epochs"], rng)

    n_proto = len(prototypes)
    dim = prototypes.shape[1]
    # Write weights.bin
    out = struct.pack("<3i", MAGIC, n_proto, dim)
    for i in range(n_proto):
        out += struct.pack("<B", proto_labels[i])
        out += prototypes[i].astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t n_proto = *(int32_t*)(wb + 4);
    int32_t dim = *(int32_t*)(wb + 8);
    if (n_proto <= 0 || dim != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + n_proto * (1 + (long)dim * 4);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *prototypes = malloc(n_proto * dim * sizeof(float));
    unsigned char *proto_labels = malloc(n_proto);
    unsigned char *ptr = wb + 12;
    for (int i = 0; i < n_proto; i++) {
        proto_labels[i] = *ptr++;
        memcpy(prototypes + i * dim, ptr, dim * sizeof(float));
        ptr += dim * 4;
    }
    free(wb);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != dim) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, dim); return 3; }
        float best_dist = 1e30f; unsigned char best_label = 0;
        for (int p = 0; p < n_proto; p++) {
            float dist = 0.0f;
            const float *proto = prototypes + p * dim;
            for (int d = 0; d < dim; d++) {
                float diff = (float)xi[d] - proto[d];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_label = proto_labels[p];
            }
        }
        put_rec(stdout, &best_label, 1);
    }
    return 0;
}
```