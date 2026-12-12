```hypothesis
Family: label-lvq (Learning Vector Quantization). LVQ learns multiple prototypes per class (3/class = 30 total) via competitive learning, capturing non-linear boundaries that a single linear separator misses. Optdigits is a classic prototype-friendly task (small 8x8 images, distinct stroke patterns). Inference computes 30 squared L2 distances (30*64=1920 FLOPs) — still tiny, should run well under label-linear's 5058 Ir/item. Fixed hyperparameters (no tuning split used). Failure: dev accuracy < 0.9613 (label-linear) or Ir/item > 5058.
```
```python
import json, struct, sys

import numpy as np

SEED = 1
N_PROTOS_PER_CLASS = 3
EPOCHS = 30
LR_START = 0.1
LR_END = 0.01


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_init(X, y, n_classes, n_per_class, rng):
    protos = []
    proto_classes = []
    for c in range(n_classes):
        Xc = X[y == c]
        if len(Xc) == 0:
            continue
        idx = rng.choice(len(Xc), min(n_per_class, len(Xc)), replace=False)
        centroids = Xc[idx].copy()
        for _ in range(10):
            dists = np.sum((Xc[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
            assign = np.argmin(dists, axis=1)
            for k in range(len(centroids)):
                mask = assign == k
                if np.any(mask):
                    centroids[k] = Xc[mask].mean(axis=0)
        protos.append(centroids)
        proto_classes.extend([c] * len(centroids))
    return np.vstack(protos), np.array(proto_classes, dtype=np.uint8)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    rng = np.random.default_rng(SEED)

    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = ((X_bytes - mu) / sd).astype(np.float32)

    protos, proto_classes = kmeans_init(X, y, C, N_PROTOS_PER_CLASS, rng)
    n_protos = len(protos)

    lr = LR_START
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X))
        for i in order:
            x = X[i]
            yi = y[i]
            dists = np.sum((protos - x) ** 2, axis=1)
            k = np.argmin(dists)
            if proto_classes[k] == yi:
                protos[k] += lr * (x - protos[k])
            else:
                protos[k] -= lr * (x - protos[k])
        lr = LR_START * (LR_END / LR_START) ** ((epoch + 1) / EPOCHS)

    magic = 0x4C565131
    out = struct.pack("<3i", magic, n_protos, d)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += protos.astype("<f4").tobytes()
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_protos = hd[1], d = hd[2];
    if (n_protos <= 0 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 8L * d + 4L * n_protos * d + n_protos;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(wb + 12);
    const float *sd = mu + d;
    const float *protos = sd + d;
    const unsigned char *proto_classes = (const unsigned char *)(protos + (long)n_protos * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mu[j]) / sd[j];
        }
        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int p = 0; p < n_protos; p++) {
            const float *proto = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xnorm[j] - proto[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = proto_classes[p];
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```