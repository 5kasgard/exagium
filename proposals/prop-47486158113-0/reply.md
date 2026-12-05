```hypothesis
Family: label-lvq (Learning Vector Quantization). Opdigits 8x8 digits have distinct prototype shapes; LVQ learns a small set of per-class prototypes (e.g., 3–5 per class) and classifies by nearest prototype. Inference is O(prototypes * dims) ≈ 30*64 ops, far faster than k-NN. If dev accuracy ≤ 0.961 (label-linear) or cost ≥ label-mlp16, the prototype assumption fails or implementation is inefficient.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
INIT_ALPHA = 0.1
EPOCHS = 30
CANDIDATES = [1, 2, 3, 4, 5, 6, 8, 10]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def lvq_train(X, y, n_protos_per_class, n_classes, dims, rng, epochs=EPOCHS, alpha0=INIT_ALPHA):
    protos = []
    proto_labels = []
    for c in range(n_classes):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=min(n_protos_per_class, len(idx)), replace=False)
        protos.append(X[chosen].astype(np.float32))
        proto_labels.append(np.full(len(chosen), c, dtype=np.uint8))
    if not protos:
        return np.zeros((0, dims), np.float32), np.zeros(0, np.uint8)
    protos = np.vstack(protos)
    proto_labels = np.concatenate(proto_labels)
    n_protos = len(protos)

    for epoch in range(epochs):
        alpha = alpha0 * (1.0 - epoch / epochs)
        order = rng.permutation(len(X))
        for idx in order:
            x = X[idx].astype(np.float32)
            y_true = y[idx]
            diff = protos - x
            dists = np.sum(diff * diff, axis=1)
            j = np.argmin(dists)
            if proto_labels[j] == y_true:
                protos[j] += alpha * (x - protos[j])
            else:
                protos[j] -= alpha * (x - protos[j])
    return protos, proto_labels

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, dims = X.shape
    n_classes = card["classes"]

    split = int(n * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    best_acc = -1.0
    best_nppc = CANDIDATES[0]

    for nppc in CANDIDATES:
        rng = np.random.default_rng(SEED + nppc * 1000)
        protos, labels = lvq_train(X_train, y_train, nppc, n_classes, dims, rng)
        if len(protos) == 0:
            continue
        # predict on validation
        diff = protos[:, None, :] - X_val[None, :, :].astype(np.float32)
        dists = np.sum(diff * diff, axis=2)
        preds = labels[np.argmin(dists, axis=0)]
        acc = (preds == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_nppc = nppc

    rng = np.random.default_rng(SEED + best_nppc * 1000 + 999)
    protos, labels = lvq_train(X, y, best_nppc, n_classes, dims, rng)

    magic = 0x3151564C
    n_protos = len(protos)
    header = struct.pack("<4I", magic, n_protos, dims, n_classes)
    proto_bytes = protos.astype("<f4").tobytes()
    label_bytes = labels.astype("<u1").tobytes()
    open(sys.argv[4], "wb").write(header + proto_bytes + label_bytes)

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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x3151564C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t n_protos = hd[1];
    uint32_t dims = hd[2];
    uint32_t n_classes = hd[3];
    if (n_protos == 0 || dims == 0 || n_classes == 0 || n_classes > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expected = 16 + (long)n_protos * ((long)dims * 4 + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *protos = (const float *)(hd + 4);
    const unsigned char *proto_labels = (const unsigned char *)(protos + (long)n_protos * dims);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != dims) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, dims); return 3; }

        float best_dist = 1e30f;
        unsigned char best_label = 0;
        for (uint32_t p = 0; p < n_protos; p++) {
            const float *proto = protos + (long)p * dims;
            float dist = 0.0f;
            for (uint32_t d = 0; d < dims; d++) {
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