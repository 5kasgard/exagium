```hypothesis
Family: label-lvq (Learning Vector Quantization). LVQ learns a small set of prototypes per class (3/class = 30 total) and classifies by nearest prototype. It captures non-linear boundaries better than a linear model while keeping inference extremely cheap (~1900 FLOPs/item). The optdigits pixels (0..16) are low-dimensional and clustered, making them ideal for prototype-based methods. If dev accuracy does not exceed 0.9613, the data is either linearly separable or the prototype count is insufficient.
```
```python
"""LVQ family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses prototypes-per-class on tuning split (last 20%),
then trains on all data. Exports: magic 0x4C565131, d, n_protos, C; float32 protos[n_protos][d]; uint8 proto_classes[n_protos]."""
import json, math, struct, sys

import numpy as np

SEED = 1
EPOCHS = 30
LR_START, LR_END = 0.1, 0.01
CANDIDATE_PROTOS = [1, 2, 3, 5]  # prototypes per class to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_lvq(X, y, d, C, n_protos_per_class, epochs, lr_start, lr_end, rng):
    """Train LVQ, return prototypes (n_protos, d) and proto_classes (n_protos,)."""
    protos_list = []
    proto_classes_list = []
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        rng.shuffle(idx)
        chosen = idx[:n_protos_per_class]
        for i in chosen:
            protos_list.append(X[i].astype(np.float32))
            proto_classes_list.append(c)
    if not protos_list:
        return np.zeros((0, d), np.float32), np.zeros(0, np.uint8)
    protos = np.array(protos_list, dtype=np.float32)
    proto_classes = np.array(proto_classes_list, dtype=np.uint8)
    n_protos = protos.shape[0]

    n = X.shape[0]
    order = np.arange(n)
    for epoch in range(epochs):
        rng.shuffle(order)
        lr = lr_start * (lr_end / lr_start) ** (epoch / (epochs - 1)) if epochs > 1 else lr_start
        for i in order:
            x = X[i].astype(np.float32)
            target = y[i]
            diff = protos - x
            dist2 = np.sum(diff * diff, axis=1)
            best = np.argmin(dist2)
            if proto_classes[best] == target:
                protos[best] += lr * (x - protos[best])
            else:
                protos[best] -= lr * (x - protos[best])
    return protos, proto_classes


def evaluate(X, y, protos, proto_classes):
    if protos.shape[0] == 0:
        return 0.0
    n = X.shape[0]
    correct = 0
    for i in range(n):
        x = X[i].astype(np.float32)
        diff = protos - x
        dist2 = np.sum(diff * diff, axis=1)
        best = np.argmin(dist2)
        if proto_classes[best] == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]

    # Split: last 20% for tuning
    n = X.shape[0]
    split = int(n * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    # Choose best prototypes-per-class on tuning split
    best_nppc = CANDIDATE_PROTOS[0]
    best_acc = -1.0
    base_rng = np.random.default_rng(SEED)
    for nppc in CANDIDATE_PROTOS:
        # Derive a deterministic seed for this config
        cfg_seed = int(base_rng.integers(0, 2**31))
        rng = np.random.default_rng(cfg_seed)
        protos, proto_classes = train_lvq(X_train, y_train, d, C, nppc, EPOCHS, LR_START, LR_END, rng)
        acc = evaluate(X_tune, y_tune, protos, proto_classes)
        if acc > best_acc:
            best_acc = acc
            best_nppc = nppc

    # Retrain on full dataset with best config
    final_rng = np.random.default_rng(SEED)
    protos, proto_classes = train_lvq(X, y, d, C, best_nppc, EPOCHS, LR_START, LR_END, final_rng)
    n_protos = protos.shape[0]

    # Write weights
    magic = 0x4C565131  # "LVQ1"
    out = struct.pack("<4i", magic, d, n_protos, C)
    out += protos.astype("<f4").tobytes()
    out += proto_classes.astype("<u1").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* LVQ inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output record: 1 byte class (argmin Euclidean distance to prototypes). */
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
    int d = hd[1], n_protos = hd[2], C = hd[3];
    if (d <= 0 || n_protos <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + (long)n_protos * d * 4 + (long)n_protos;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *protos = (const float *)(hd + 4);
    const unsigned char *proto_classes = (const unsigned char *)(protos + (long)n_protos * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_float = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) x_float[j] = (float)xi[j];
        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int p = 0; p < n_protos; p++) {
            const float *proto = protos + (long)p * d;
            float dist2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = x_float[j] - proto[j];
                dist2 += diff * diff;
            }
            if (dist2 < best_dist) {
                best_dist = dist2;
                best_class = proto_classes[p];
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    free(x_float);
    return 0;
}
```