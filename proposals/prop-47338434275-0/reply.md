```hypothesis
Family: label-lvq (Learning Vector Quantization). 
Why: LVQ learns a small set of prototypes per class in the z-scored pixel space, capturing non-linear boundaries that logistic regression misses while staying extremely fast (≈50 prototypes × 64 dims = 3200 FLOPs/item). Optdigits' spatial structure benefits from local prototypes. 
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or latency ≥ 8000 Ir/item.
```
```python
import json, struct, sys

import numpy as np

SEED = 1
N_PROTO_PER_CLASS = 5
LVQ_EPOCHS = 20
LR_INIT = 0.1
LR_FINAL = 0.01
KMEANS_ITERS = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, k, rng, iters=10):
    n, d = X.shape
    centroids = np.zeros((k, d), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None] - centroids[:i]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    for _ in range(iters):
        dist2 = np.sum((X[:, None] - centroids) ** 2, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(k, dtype=np.int32)
        for j in range(n):
            c = assign[j]
            new_centroids[c] += X[j]
            counts[c] += 1
        for c in range(k):
            if counts[c] > 0:
                centroids[c] = new_centroids[c] / counts[c]
            else:
                centroids[c] = X[rng.integers(n)]
    return centroids


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    rng = np.random.default_rng(SEED)

    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mean) / std).astype(np.float32)

    prototypes_list = []
    proto_classes = []
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            for _ in range(N_PROTO_PER_CLASS):
                prototypes_list.append(rng.normal(size=d).astype(np.float32))
                proto_classes.append(c)
        else:
            cents = kmeans(Xc, N_PROTO_PER_CLASS, rng, KMEANS_ITERS)
            prototypes_list.append(cents)
            proto_classes.extend([c] * N_PROTO_PER_CLASS)

    prototypes = np.vstack(prototypes_list).astype(np.float32)
    proto_classes = np.array(proto_classes, dtype=np.uint8)
    n_proto = len(prototypes)

    n = X.shape[0]
    lr = LR_INIT
    for epoch in range(LVQ_EPOCHS):
        order = rng.permutation(n)
        for idx in order:
            x = X[idx]
            y_true = y[idx]
            dist2 = np.sum((prototypes - x) ** 2, axis=1)
            nearest = np.argmin(dist2)
            y_proto = proto_classes[nearest]
            diff = x - prototypes[nearest]
            if y_proto == y_true:
                prototypes[nearest] += lr * diff
            else:
                prototypes[nearest] -= lr * diff
        lr = LR_INIT * (LR_FINAL / LR_INIT) ** ((epoch + 1) / LVQ_EPOCHS)

    out = struct.pack("<4i", 0x4C565131, d, n_proto, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += prototypes.astype("<f4").tobytes()
    out += proto_classes.astype("<u1").tobytes()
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_proto = hd[2], C = hd[3];
    if (d <= 0 || n_proto <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *prototypes = std + d;
    const unsigned char *proto_class = (const unsigned char *)(prototypes + (long)n_proto * d);

    long expected = 16 + (long)d * 4 + (long)d * 4 + (long)n_proto * d * 4 + (long)n_proto;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *encoded = malloc(sizeof(float) * d);
    float *dist2 = malloc(sizeof(float) * n_proto);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            encoded[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int p = 0; p < n_proto; p++) {
            float sum = 0.0f;
            const float *proto = prototypes + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = encoded[j] - proto[j];
                sum += diff * diff;
            }
            dist2[p] = sum;
        }

        int best_p = 0;
        for (int p = 1; p < n_proto; p++) {
            if (dist2[p] < dist2[best_p]) best_p = p;
        }
        unsigned char best = proto_class[best_p];
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```